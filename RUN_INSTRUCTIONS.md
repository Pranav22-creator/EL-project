# Exact Commands to Run the Simplified Project

## 1. Install Dependencies (First Time Only)
```powershell
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

## 2. Train & Evaluate the Single XGBoost Model (Optional — Already Trained & Saved)
```powershell
python run_pipeline.py
```

## 3. Run Automated Acceptance Tests
```powershell
python -m pytest tests/test_acceptance.py -v
```

## 4. Start the FastAPI Backend (Terminal 1)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- Health check: `http://127.0.0.1:8000/api/health`
- API docs: `http://127.0.0.1:8000/docs`

## 5. Start the 4-Page React Dashboard (Terminal 2)
```powershell
cd frontend
npm run dev
```
- Open in browser: `http://127.0.0.1:5173/`
