@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  DeepSearch - Week 10 Web Search Agent
echo ============================================
python -c "import flask, requests, bs4" >nul 2>nul
if errorlevel 1 (
  echo [1/2] Installing Python dependencies...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency installation failed. Please run: python -m pip install -r requirements.txt
    pause
    exit /b 1
  )
)
echo [2/2] Starting http://127.0.0.1:8000
echo Press Ctrl+C to stop.
python app.py
pause
