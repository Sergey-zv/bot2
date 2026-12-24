@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run install.bat
  pause
  exit /b 1
)
fltmc >nul 2>&1
if errorlevel 1 (
  echo The game runs elevated: administrator rights are required for input.
  echo Confirm the UAC prompt to launch this script as administrator...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  if errorlevel 1 pause
  exit /b
)
title BossLoop bot
.venv\Scripts\python.exe bot.py
pause
