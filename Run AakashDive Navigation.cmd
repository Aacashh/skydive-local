@echo off
setlocal
cd /d "%~dp0"
set "RUN=training\output\navigation-%RANDOM%-%RANDOM%"
".venv\Scripts\python.exe" -X utf8 -u -m training.train_navigation --output "%RUN%" %*
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X utf8 -u -m training.nav_browser "%RUN%"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X utf8 -u -m training.nav_transfer "%RUN%"
if errorlevel 1 exit /b 1
echo Local training and browser checks finished. Reports in "%RUN%".
