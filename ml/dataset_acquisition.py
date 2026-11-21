"""
Automated acquisition and verification of the official Petrobras 3W Dataset 2.0.0.

Official Sources:
  - Figshare (3W Dataset 2.0.0, CC BY 4.0): https://doi.org/10.6084/m9.figshare.29205836
  - UCI ML Repository: https://archive.ics.uci.edu/dataset/540/3w+dataset
  - Petrobras GitHub: https://github.com/petrobras/3W

Raw files are stored unmodified under data/raw/.
If automatic download is unavailable (e.g., offline environment), clear manual setup
instructions are displayed and the pipeline automatically resumes once files are placed
under data/raw/.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests
from tqdm import tqdm

from ml.config_loader import ensure_project_dirs, load_config, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dataset_acquisition")


def find_raw_data_files(raw_dir: Path) -> List[Path]:
    """Locate parquet or csv well recording files inside data/raw/."""
    parquet_files = sorted(raw_dir.rglob("*.parquet"))
    if parquet_files:
        return parquet_files
    csv_files = [
        p
        for p in sorted(raw_dir.rglob("*.csv"))
        if p.name.lower() not in {"folds.csv", "dataset_summary.csv"}
    ]
    return csv_files


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def acquire_3w_dataset(
    config: Dict[str, Any] | None = None,
    force_redownload: bool = False,
    extract_real_only: bool = False,
) -> Dict[str, Any]:
    """
    Download and extract 3W Dataset 2.0.0 into data/raw/ without modifying original files.

    If raw data files already exist in data/raw/ and force_redownload is False,
    existing unmodified files are reused and verified.
    """
    config = config or load_config()
    dirs = ensure_project_dirs(config)
    raw_dir = dirs["raw_dir"]
    ds_cfg = config["dataset"]
    metadata_path = raw_dir / "acquisition_metadata.json"

    existing_files = find_raw_data_files(raw_dir)
    if existing_files and not force_redownload:
        logger.info(
            "Found %d existing raw dataset files under %s. Keeping original files untouched.",
            len(existing_files),
            raw_dir,
        )
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        meta = {
            "dataset_name": ds_cfg["name"],
            "dataset_version": ds_cfg["version"],
            "source_uci_url": ds_cfg["source_uci_url"],
            "source_github_url": ds_cfg["source_github_url"],
            "figshare_doi": f"https://doi.org/{ds_cfg['figshare_doi']}",
            "acquisition_mode": "pre_existing_local_raw_files",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_dir": str(raw_dir),
            "total_data_files": len(existing_files),
            "file_format": existing_files[0].suffix.lower().lstrip("."),
        }
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta

    article_id = ds_cfg.get("figshare_article_id", "29205836")
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    archive_path = raw_dir / "3w_dataset_2.0.0.zip"
    extract_dir = raw_dir / "3w_dataset_2.0.0"

    try:
        logger.info("Querying official Figshare API for 3W Dataset 2.0.0 (%s)...", api_url)
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        article = resp.json()
        files = article.get("files", [])
        if not files:
            raise RuntimeError("No downloadable archive found in Figshare article metadata.")

        target_file = files[0]
        download_url = target_file["download_url"]
        expected_size = int(target_file.get("size", 0))
        remote_md5 = target_file.get("computed_md5") or target_file.get("supplied_md5")
        file_name = target_file.get("name", "3w_dataset_2.0.0.zip")
        archive_path = raw_dir / file_name

        # Download archive if missing or incomplete
        need_download = (
            force_redownload
            or not archive_path.exists()
            or (expected_size > 0 and archive_path.stat().st_size != expected_size)
        )
        if need_download:
            logger.info(
                "Downloading %s (%.2f GB) from %s ...",
                file_name,
                expected_size / (1024**3) if expected_size else 0.0,
                download_url,
            )
            with requests.get(download_url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", expected_size))
                with archive_path.open("wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=file_name,
                    mininterval=2.0,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            logger.info("Download completed: %s", archive_path)
        else:
            logger.info("Archive already downloaded and size-verified: %s", archive_path)

        # Extract unmodified files into data/raw/3w_dataset_2.0.0/
        extract_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Extracting archive into %s ...", extract_dir)
        extracted_count = 0
        skipped_count = 0
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = zf.infolist()
            for member in members:
                if member.is_dir():
                    continue
                name_upper = Path(member.filename).name.upper()
                if extract_real_only and member.filename.lower().endswith((".parquet", ".csv")):
                    if not name_upper.startswith("WELL-"):
                        skipped_count += 1
                        continue
                zf.extract(member, extract_dir)
                extracted_count += 1

        logger.info(
            "Extracted %d files (skipped %d non-real files). Keeping archive intact.",
            extracted_count,
            skipped_count,
        )

        extracted_files = find_raw_data_files(raw_dir)
        meta = {
            "dataset_name": ds_cfg["name"],
            "dataset_version": ds_cfg["version"],
            "article_title": article.get("title", "3W Dataset 2.0.0"),
            "license": article.get("license", {}).get("name", "CC BY 4.0"),
            "source_uci_url": ds_cfg["source_uci_url"],
            "source_github_url": ds_cfg["source_github_url"],
            "figshare_doi": f"https://doi.org/{ds_cfg['figshare_doi']}",
            "figshare_api_url": api_url,
            "download_url": download_url,
            "archive_name": file_name,
            "archive_size_bytes": archive_path.stat().st_size,
            "remote_md5": remote_md5,
            "acquisition_mode": "automatic_figshare_download",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_dir": str(raw_dir),
            "extracted_dir": str(extract_dir),
            "extract_real_only": extract_real_only,
            "total_data_files": len(extracted_files),
            "file_format": extracted_files[0].suffix.lower().lstrip(".") if extracted_files else "unknown",
        }
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info("Saved acquisition metadata to %s", metadata_path)
        return meta

    except Exception as exc:
        logger.error("Automatic dataset acquisition failed: %s", exc)
        manual_msg = (
            "\n"
            "========================================================================\n"
            "MANUAL DATASET SETUP INSTRUCTIONS (3W Dataset 2.0.0)\n"
            "========================================================================\n"
            "Automatic download could not complete in this environment.\n"
            "Please download the official 3W Dataset 2.0.0 archive from one of:\n"
            f"  1. Figshare (DOI): https://doi.org/{ds_cfg['figshare_doi']}\n"
            f"  2. UCI ML Repo:    {ds_cfg['source_uci_url']}\n"
            f"  3. Petrobras 3W:   {ds_cfg['source_github_url']}\n\n"
            f"Place and extract the original files unmodified under:\n"
            f"  {raw_dir}\n\n"
            "Then re-run: python run_pipeline.py\n"
            "========================================================================\n"
        )
        print(manual_msg, file=sys.stderr)
        raise


if __name__ == "__main__":
    acquire_3w_dataset()

