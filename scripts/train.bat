@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo 먼저 scripts\setup_windows.bat 를 실행하세요.
  exit /b 1
)
if not exist "data\train.csv" (
  echo 학습 데이터가 없습니다. 샘플 CSV를 data\train.csv 로 넣은 뒤 다시 실행하세요.
  exit /b 1
)
".venv\Scripts\python.exe" train.py %*
