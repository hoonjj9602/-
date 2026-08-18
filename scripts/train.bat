@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo 먼저 scripts\setup_windows.bat 를 실행하세요.
  exit /b 1
)
".venv\Scripts\python.exe" train.py %*
