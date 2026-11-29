@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" (
  echo ArchDiagram AI is not set up yet. Double-click setup.bat first.
  pause
  exit /b 1
)
echo Starting ArchDiagram AI with network access (other computers on your network can connect) ...
".venv\Scripts\python.exe" -m archdiag.server --port 8765 --lan --open
pause
