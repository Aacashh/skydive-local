@echo off
cd /d "%~dp0"
wsl -d Ubuntu -- python3 training/owl_colab.py
if errorlevel 1 goto failed
echo.
echo Dataset v2 uses 131072 training views and a matched supervised and reward comparison.
echo A successful request uses Colab compute units immediately for up to 3 hours plus transfers and cleanup.
echo Keep this console open until the results download and release is confirmed.
choice /C YN /N /M "Request H100, A100 or L4 and run the full comparison now? [Y/N] "
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 0
wsl -d Ubuntu -- python3 training/owl_colab.py --start
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Check the message above. If interrupted during allocation, check Colab sessions.
pause
exit /b 1
