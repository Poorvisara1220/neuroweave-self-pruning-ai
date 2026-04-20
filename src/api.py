from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import json
import os

app = FastAPI(title="NeuroWeave Metrics API")

os.makedirs('results/plots', exist_ok=True)
app.mount("/plots-static", StaticFiles(directory="results/plots"), name="plots")

def get_metrics_data():
    try:
        with open('results/metrics.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {"error": "Metrics not found. Please run training first."}

@app.get("/metrics")
def get_metrics():
    return get_metrics_data()

@app.get("/sparsity")
def get_sparsity():
    data = get_metrics_data()
    if "error" in data: return data
    return {k: v.get('overall_sparsity') for k, v in data.items() if k.startswith('lambda')}

@app.get("/model-info")
def get_model_info():
    data = get_metrics_data()
    if "error" in data: return data
    return data.get('model_info', {"error": "Model info not available"})

@app.get("/plots")
def list_plots():
    plots = []
    if os.path.exists('results/plots'):
        plots = os.listdir('results/plots')
    return {"available_plots": [f"/plots-static/{p}" for p in plots]}
