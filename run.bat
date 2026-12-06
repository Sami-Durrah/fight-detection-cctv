@echo off
cd /d "%~dp0"
set PY=%~dp0..\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo Starting Streamlit on http://localhost:8505 (first start can take ~30s)
start "" cmd /c "timeout /t 15 >nul & start http://localhost:8505"
"%PY%" -m streamlit run app.py --server.port 8505 --server.headless true --browser.gatherUsageStats false
