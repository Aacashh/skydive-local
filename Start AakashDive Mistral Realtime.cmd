@echo off
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -X utf8 -m app.desktop_operator --mistral-realtime --endpoint-frames 24 %*
