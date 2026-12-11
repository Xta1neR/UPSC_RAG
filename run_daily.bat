@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
python daily_job.py >> data\logs\daily_task.log 2>&1
