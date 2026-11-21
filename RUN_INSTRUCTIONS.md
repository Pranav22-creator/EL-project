# Run Instructions

Follow this exact reproducible sequence from the project root directory.

## 1. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

## 2. Install React Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

## 3. Acquire Dataset & Run Full ML Pipeline
This downloads the official **3W Dataset 2.0.0** (CC BY 4.0) unmodified into `data/raw/`, inspects its schema, validates and cleans all real recordings, performs causal sliding windowing and feature extraction, enforces strictly disjoint well-wise train/val/test splits, trains **Baseline → Tuned → Final XGBoost** (single primary classifier), computes unseen-well evaluation, 5-fold cross-well validation, early-warning lead-time analysis, TreeSHAP explainability, error analysis, evaluation figures, and the automated validation report:

```powershell
python run_pipeline.py
```

*(If `data/raw/` already contains the official 3W Dataset 2.0.0 files, you can run `python run_pipeline.py --skip-download`.)*

## 4. Run Automated Acceptance Tests
```powershell
pytest tests/test_acceptance.py -v
```

## 5. Start the FastAPI Backend (Loads Saved Model — No Retraining)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- API Health Check: `http://127.0.0.1:8000/api/health`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

## 6. Start the React + TypeScript Industrial Dashboard
In a second terminal:
```powershell
cd frontend
npm run dev
```
Open the dashboard at: `http://127.0.0.1:5173`

