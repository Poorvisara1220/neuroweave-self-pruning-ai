Write-Host "Creating Virtual Environment..."
python -m venv venv
.\venv\Scripts\Activate.ps1

Write-Host "Installing requirements..."
pip install -r requirements.txt

Write-Host "Running Pipeline (Training + Evaluation)..."
python -m src.main

Write-Host "Starting FastAPI Server..."
Start-Process "uvicorn" -ArgumentList "src.api:app", "--reload"
Write-Host "Server running at http://localhost:8000. Press any key to exit..."
$Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
