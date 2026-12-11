@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
python server.py >> data\logs\server.log 2>&1
