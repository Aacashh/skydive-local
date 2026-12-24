@echo off
setlocal
cd /d "%~dp0"
echo ============================================================================
echo   AakashDive Qwen3.5-9B Real-Time CUA Training (Colab A100 Auto-Allocator)
echo ============================================================================
echo.
echo [1/3] Checking/building 9B RIL v1 multimodal dataset bundle...
if not exist "training\generated\cua9b_dataset_v2\manifest.json" (
    .\.venv\Scripts\python.exe -X utf8 -u -m training.cua_data
    if errorlevel 1 goto failed
) else (
    echo   Dataset bundle found at training\generated\cua9b_dataset_v2\manifest.json
)
echo.
echo [2/3] Running offline preflight (0 GPU credits)...
.\.venv\Scripts\python.exe -X utf8 -u -m training.cua_colab
if errorlevel 1 goto failed
echo.
echo Preflight passed. Launching will:
echo   1. Poll Google Colab for A100 GPUs every 120 seconds (A100-only, unlimited rounds)
echo   2. Train Qwen/Qwen3.5-9B (ALL 32 layers incl. linear_attn + visual.merger)
echo   3. Run Stage 1 SFT Warmup ^> Held-out stopping gate ^> Stage 2 DAPO-GRPO (G=8, KL=0.03) ^> Stage 3 GGUF+mmproj
echo   4. Stream verified resumable checkpoints locally to training\output\cua9b-*\checkpoints\
echo   5. Auto-resume on disconnect or 3-hour cap and release VM cleanly on exit
echo.
choice /C FBN /N /M "Start [F]oreground, [B]ackground (unattended), or [N]o/Cancel? "
if errorlevel 3 exit /b 0
if errorlevel 2 goto start_bg
if errorlevel 1 goto start_fg
exit /b 0

:start_bg
echo.
echo Starting unattended background A100 allocator & checkpoint saver...
.\.venv\Scripts\python.exe -X utf8 -u -m training.cua_colab --start --background
if errorlevel 1 goto failed
echo.
echo Background runner started. Use:
echo   .\.venv\Scripts\python.exe -m training.cua_colab --status
echo   .\.venv\Scripts\python.exe -m training.cua_colab --stop
pause
exit /b 0

:start_fg
echo.
echo Starting foreground A100 allocator & training monitor (Ctrl+C cancels cleanly)...
.\.venv\Scripts\python.exe -X utf8 -u -m training.cua_colab --start
if errorlevel 1 goto failed
echo.
echo Training completed and Colab runtime released.
pause
exit /b 0

:failed
echo.
echo Runner exited with an error. Check the messages above.
pause
exit /b 1
