@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Set up Python using README.md before running AakashDive.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 -m app.desktop_operator %*
if errorlevel 1 pause
