@echo off
chcp 65001 >nul
cd /d "%~dp0"
title BossBot - сборка zip для друга

set "ZIPNAME=BossBot_for_friend.zip"
set "STAGE=%TEMP%\BossBot_build_%RANDOM%_%RANDOM%"
set "ROOT=%STAGE%\BossBot"

echo Собираю релиз в: %ZIPNAME%
mkdir "%ROOT%\profiles" || goto err

for %%F in (bot.py vision.py win_input.py requirements.txt install.bat run.bat README_FRIEND.txt build_release.bat) do (
    if exist "%%F" copy /Y "%%F" "%ROOT%\" >nul || goto err
)

for %%P in (podvodny_klyk bluzhdayushchiy mul_lovets_zmey) do (
    if exist "profiles\%%P" (
        robocopy "profiles\%%P" "%ROOT%\profiles\%%P" /E /XD logs __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS >nul
        if errorlevel 8 goto err
    )
)

if exist "%ZIPNAME%" del /Q "%ZIPNAME%" >nul 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -Command "Compress-Archive -Path '%ROOT%' -DestinationPath '%~dp0%ZIPNAME%'"
if errorlevel 1 goto err

rmdir /S /Q "%STAGE%" >nul 2>nul
echo.
echo ГОТОВО: %~dp0%ZIPNAME%
echo Этот zip можно скинуть другу: пусть распакует, запустит install.bat и потом run.bat.
dir "%ZIPNAME%"
pause
exit /b 0

:err
echo.
echo ОШИБКА сборки. Проверь, что запускаешь build_release.bat из папки проекта бота.
rmdir /S /Q "%STAGE%" >nul 2>nul
pause
exit /b 1
