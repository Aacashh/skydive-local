@echo off
setlocal
cd /d "%~dp0"
echo ============================================================================
echo   AakashDive Controlled Experiment 2 — WSL Colab CLI (A100 80/40 GB then L4, 15 min between rounds)
echo ============================================================================
echo.
wsl -d Ubuntu -- python3 -u -m training.run_experiment_v2_wsl --start
if errorlevel 1 goto failed
echo.
echo WSL Experiment 2 completed and runtime release verified.
pause
exit /b 0
:failed
echo.
echo WSL Experiment 2 stopped due to an error. Check runs\experiment_v2_wsl.log.
pause
exit /b 1
