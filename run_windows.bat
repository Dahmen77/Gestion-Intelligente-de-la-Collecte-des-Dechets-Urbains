@echo off
cd /d "%~dp0"
echo === EcoSmart: first run installs the libraries (several minutes), later runs start at once ===
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv 2>nul
  if errorlevel 1 py -3.12 -m venv .venv 2>nul
  if errorlevel 1 (
    echo.
    echo Python 3.11 or 3.12 was not found. Install Python 3.11 from python.org, tick "Add python.exe to PATH", then run this file again.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo The installation failed. Read the message above, then run this file again.
  pause
  exit /b 1
)
python app.py
pause
