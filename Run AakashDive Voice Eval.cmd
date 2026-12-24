@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m tools.navigation_eval
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -X utf8 -u -m tools.human_eval %*
if errorlevel 1 goto failed
echo Evaluating trained workflow navigation separately from rules and speech.
".venv-training\Scripts\python.exe" -X utf8 -u -m training.workflow_navigation
if errorlevel 1 goto failed
echo Checkpoint results in runs\workflow-comparison.
echo Review runs\human-eval\review.html. Pause Live before playing audio.
pause
exit /b 0
:failed
echo Evaluation failed. See the error above.
pause
exit /b 1
