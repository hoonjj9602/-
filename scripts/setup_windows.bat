@echo off
setlocal
cd /d "%~dp0\.."

where python >nul 2>nul
if errorlevel 1 (
  echo python 이 PATH에 없습니다. python.org 에서 Python 3.11 또는 3.12를 설치하세요.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" check_gpu.py
if errorlevel 1 exit /b 1

echo.
echo 설치가 끝났습니다. 이어서 학습하려면:
echo   scripts\train.bat
echo 데모 화면을 열려면:
echo   scripts\demo.bat
