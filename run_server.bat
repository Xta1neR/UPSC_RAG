@echo off
cd /d "%~dp0"
if not exist "data\logs" mkdir "data\logs"
"%~dp0.venv\Scripts\python.exe" server.py >> data\logs\server.log 2>&1
