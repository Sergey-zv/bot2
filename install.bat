@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3 is not installed. Install Python 3.10+ and enable Add Python to PATH.
  pause
  exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 goto err
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto err
echo Setup complete. Run install_nn.bat once, then run.bat / run_one_cycle.bat.
pause
exit /b 0
:err
echo Installation failed. Check Python and your internet connection.
pause
exit /b 1

