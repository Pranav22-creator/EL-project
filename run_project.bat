@echo off
setlocal EnableExtensions
title Oil-Well Early-Warning Dashboard Launcher

REM Always run relative to the repository root (handles spaces in folder paths)
cd /d "%~dp0"
set "PROJECT_DIR=%CD%"

set "RETRAIN=0"
set "CHECK_ONLY=0"
for %%A in (%*) do (
    if /I "%%~A"=="--retrain" set "RETRAIN=1"
    if /I "%%~A"=="--check-only" set "CHECK_ONLY=1"
)

echo ============================================================================
echo   Oil-Well Early-Warning ^& Risk Monitor (v2.1.0)
echo   Two-Stage Hierarchical LightGBM + XGBoost  ^|  TreeSHAP  ^|  React Bits UI
echo ============================================================================
echo.

REM 1. Verify Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo         Install Python 3.10+ from https://www.python.org/downloads/
    exit /b 1
)
for /f "delims=" %%V in ('python --version 2^>^&1') do echo [OK] %%V

REM 2. Verify Node.js / npm is available
call npm --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm was not found in PATH.
    echo         Install Node.js 18+ LTS from https://nodejs.org/
    exit /b 1
)
for /f "delims=" %%V in ('call npm --version 2^>^&1') do echo [OK] npm %%V

REM 3. Check required Python packages; install from requirements.txt if missing
python -c "import fastapi, uvicorn, xgboost, lightgbm, shap, pyarrow, yaml" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing missing Python dependencies from requirements.txt...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install Python dependencies.
        exit /b 1
    )
)
echo [OK] Python ML ^& FastAPI dependencies verified

REM 4. Check frontend node_modules; install if missing
if not exist "frontend\node_modules" (
    echo [INFO] Installing frontend dependencies via npm install...
    pushd "frontend"
    call npm install
    if errorlevel 1 (
        popd
        echo [ERROR] Failed to install frontend dependencies.
        exit /b 1
    )
    popd
)
echo [OK] Frontend node_modules verified

REM 5. Check trained model artifacts; run pipeline if missing or --retrain passed
set "MODEL_READY=0"
if exist "models\xgboost_model\hierarchical_meta.json" set "MODEL_READY=1"
if exist "models\xgboost_model\final_model.json" set "MODEL_READY=1"

if "%RETRAIN%"=="1" (
    echo [INFO] --retrain flag detected. Running full pipeline...
    python run_pipeline.py
    if errorlevel 1 (
        echo [ERROR] Training pipeline failed.
        exit /b 1
    )
) else if "%MODEL_READY%"=="0" (
    echo [INFO] No saved model found. Running full pipeline to acquire data and train...
    python run_pipeline.py
    if errorlevel 1 (
        echo [ERROR] Training pipeline failed.
        exit /b 1
    )
)
echo [OK] Trained model artifacts ready

if not exist "data\raw\3w_dataset_2.0.0" (
    echo [NOTE] Raw 3W parquet folder ^(data\raw\3w_dataset_2.0.0^) not found locally.
    echo        Model Performance metrics work immediately. For live replay, run:
    echo          run_project.bat --retrain
) else (
    echo [OK] Raw 3W Dataset 2.0.0 detected for live replay
)

if "%CHECK_ONLY%"=="1" (
    echo.
    echo Prerequisites verified OK.
    exit /b 0
)

REM 6. Free stale listeners on ports 8000 and 5173
echo.
echo [INFO] Cleaning up any existing processes on ports 8000 and 5173...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }" >nul 2>&1
timeout /t 1 /nobreak >nul

REM 7. Launch FastAPI backend and React + Vite frontend in dedicated windows
echo [INFO] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Oil-Well Backend (FastAPI :8000)" cmd /k "cd /d ""%PROJECT_DIR%"" && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

echo [INFO] Starting React + Vite Frontend on http://127.0.0.1:5173 ...
start "Oil-Well Frontend (React :5173)" cmd /k "cd /d ""%PROJECT_DIR%\frontend"" && npm run dev"

REM 8. Wait up to 25s for both servers to respond
echo [INFO] Waiting for servers to become ready...
powershell -NoProfile -Command "$deadline = (Get-Date).AddSeconds(25); $ok8000 = $false; $ok5173 = $false; while ((Get-Date) -lt $deadline) { if (-not $ok8000) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok8000 = $true } } catch {} }; if (-not $ok5173) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:5173/' -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok5173 = $true } } catch {} }; if ($ok8000 -and $ok5173) { break }; Start-Sleep -Milliseconds 500 }; if ($ok8000) { Write-Host '[OK] Backend ready:  http://127.0.0.1:8000/api/health' } else { Write-Host '[WARN] Backend still starting on port 8000' }; if ($ok5173) { Write-Host '[OK] Frontend ready: http://127.0.0.1:5173/' } else { Write-Host '[WARN] Frontend still starting on port 5173' }"

echo.
echo ============================================================================
echo   Dashboard UI:     http://127.0.0.1:5173/
echo   API Health:       http://127.0.0.1:8000/api/health
echo   Swagger API Docs: http://127.0.0.1:8000/docs
echo.
echo   Tip: Close the two server windows to stop the application.
echo   Tip: Run "run_project.bat --retrain" to re-download data / retrain model.
echo ============================================================================
echo.

start "" "http://127.0.0.1:5173/"
exit /b 0
