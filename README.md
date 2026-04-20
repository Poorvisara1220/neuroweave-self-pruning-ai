# NeuroWeave: Adaptive Self-Pruning Neural Network

## Problem Statement
Modern deep learning models are incredibly powerful but often come with a massive computational cost. This makes them difficult to deploy in resource-constrained environments (like mobile devices or edge nodes). 

## Approach
NeuroWeave is a production-grade PyTorch implementation of an adaptive self-pruning neural network. It introduces a custom `PrunableLinear` layer that actively learns which connections to sever during training, guided by:
1. **Hard Pruning**: strictly masking connections when probabilities drop below a threshold.
2. **Temperature Annealing**: transitioning from soft continuous approximations to hard discrete decisions over epochs.
3. **Dynamic Regrowth**: occasionally reactivating pruned pathways that show high gradients, escaping poor local minima.
4. **FLOPs-Aware Penalty**: a custom loss function that structurally encourages sparsity without devastating accuracy.

## Architecture Architecture

```ascii
 Input (3x32x32) -> Flatten (3072)
      |
      v
 [ PrunableLinear (3072 -> 512) ] -> ReLU -> (Sparse Gate Learning)
      |
      v
 [ PrunableLinear (512 -> 256) ] -> ReLU -> (Sparse Gate Learning)
      |
      v
 [ PrunableLinear (256 -> 10) ]
      |
      v
 Softmax / Output
```

## How to Run Locally

### Via PowerShell (Recommended)
You can set up the environment, run the training pipeline, and start the FastAPI server in one command:
```powershell
.\run.ps1
```

### Manual
1. `pip install -r requirements.txt`
2. `python -m src.main` (runs training & generates plots)
3. `uvicorn src.api:app --reload` (starts API)

## How to Run with Docker
1. `docker build -t neuroweave .`
2. `docker run -p 8000:8000 neuroweave`

Note: The docker image currently runs the FastAPI server. To populate metrics, run `python -m src.main` within the container or mount a local `results` directory.

## API Usage
When the FastAPI backend is running (typically on `localhost:8000`), you can access:
- `GET /metrics` : Evaluation metrics for tested lambda configs
- `GET /sparsity`: Sparsity levels per configuration
- `GET /model-info`: Layer-wise parameter breakdown
- `GET /plots`: Returns URLs for visualizing the dynamic gating process

All results and plots are actively saved within the `/results` artifact directory.
