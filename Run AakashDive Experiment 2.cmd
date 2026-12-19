@echo off
setlocal
cd /d "%~dp0"
echo ============================================================================
echo   AakashDive Controlled Training Experiment 2 (Ambiguity + Reward v1)
echo ============================================================================
echo.
echo Running local CPU preflight, checker parity audit, and shadow workflow checks...
.\.venv\Scripts\python.exe -X utf8 -u -m training.run_experiment_v2
if errorlevel 1 goto failed
echo.
echo Preflight passed (0 GPU credits spent).
echo.
echo The controlled GPU run will:
echo   1. Acquire one Colab A100 runtime (retrying automatically on 503s)
echo   2. Run a 16-step Reward v1 + Stratified Replay smoke consistency gate
echo   3. Train 256 ambiguity-curriculum warm updates + 192 Reward v1 updates
echo   4. Compare paired dev (0..63) results against saved baseline aakash-a100-350e626ccc
echo   5. Evaluate the fresh held-out test split (1000..1127) + 64 shadow workflows
echo   6. Download all artifacts and automatically release the Colab runtime
echo.
choice /C YN /N /M "Start Controlled Experiment 2 on Colab A100 now? [Y/N] "
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 0
.\.venv\Scripts\python.exe -X utf8 -u -m training.run_experiment_v2 --start
if errorlevel 1 goto failed
echo.
echo Experiment 2 completed and runtime release verified.
pause
exit /b 0
:failed
echo.
echo Experiment 2 stopped due to an error. Check the log messages above.
pause
exit /b 1
