@echo off
setlocal
cd /d "%~dp0"
"..\bench\.venv\Scripts\python.exe" preview.py run
if errorlevel 1 pause
