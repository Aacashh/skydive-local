@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
echo AakashDive launch 2 - simulated multi-step workflows
echo Provide a completed v2 folder name to reuse its development-selected adapter.
echo Leave blank to use a fresh supervised warm-up.
set "DIVE_PARENT="
set /p "DIVE_PARENT=First run name (optional): "
if defined DIVE_PARENT goto parent
wsl -d Ubuntu -- python3 training/owl_colab.py --operator-v3
if errorlevel 1 goto failed
goto confirm
:parent
powershell.exe -NoProfile -Command "if ($env:DIVE_PARENT -cnotmatch '^aakash-(a100|h100|l4|t4)-[0-9a-f]{10}$') { exit 1 }"
if errorlevel 1 goto failed
wsl -d Ubuntu -- python3 training/owl_colab.py --operator-v3 --parent "%DIVE_PARENT%"
if errorlevel 1 goto failed
:confirm
echo One billable GPU. Requests H100, A100 and L4 in order, retrying after 60 seconds.
choice /C YN /N /M "Start launch 2 now? [Y/N] "
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 0
if defined DIVE_PARENT goto launchparent
wsl -d Ubuntu -- python3 training/owl_colab.py --operator-v3 --start
goto result
:launchparent
wsl -d Ubuntu -- python3 training/owl_colab.py --operator-v3 --parent "%DIVE_PARENT%" --start
:result
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Check the run name and messages above. If interrupted check Colab sessions.
pause
exit /b 1
