# Installation & Execution Guide

## 1. Python Environment (Development & Replay)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Core runtime packages (`numpy`, `pandas`, `PyYAML`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`, `torch`, `pytest`) power all Phase 2–8 pipelines; `streamlit`, `fastapi`, `onnx`, `onnxruntime`, `skl2onnx`, `shap`, `pyserial` are optional.

## 2. Reproducing Pipelines & Tests
```powershell
python -m src.dataset.prepare_primary
python -m src.experiments.phase4_runner
python -m src.runtime.phase5_runner
python -m src.deployment.benchmark_runner
python -m pytest -v
```
All `41` automated tests pass on CPU without internet connectivity.

## 3. Running the Dashboard & Edge Service
- Dashboard (requires `streamlit`): `streamlit run app.py`
- Offline Edge Service (headless, no Streamlit/FastAPI required): `python -c "from src.deployment.edge_service import EdgeMonitoringService, start_edge_http_server; svc=EdgeMonitoringService(); s,_=start_edge_http_server(svc, port=8085); input('Press Enter to stop')"`
