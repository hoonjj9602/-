@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo 먼저 scripts\setup_windows.bat 를 실행하세요.
  exit /b 1
)
if not exist "models\diagbert\config.json" (
  echo 학습된 모델이 없습니다. 먼저 scripts\train.bat 를 실행하세요.
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
