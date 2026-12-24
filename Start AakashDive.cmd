@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Set up Python and Playwright using README.md before running AakashDive.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 -m app.aakashdive
if errorlevel 1 pause
