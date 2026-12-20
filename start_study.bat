@echo off
cd /d "%~dp0"
if not exist "data\logs" mkdir "data\logs"
powershell -NoProfile -Command "try { Invoke-RestMethod http://127.0.0.1:8000/api/ping -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    start "UPSC RAG Server" /min cmd /c ""%~dp0.venv\Scripts\python.exe" server.py >> data\logs\server.log 2>&1"
    timeout /t 3 /nobreak >nul
)
start "" "http://localhost:8000"
