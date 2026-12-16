@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "py=%USERPROFILE%\.platformio\penv\Scripts\python.exe"
if not exist "%py%" set "py=python"
if "%~1"=="" goto usage
"%py%" -B "%~dp0tools\select_model.py" %*
set "rc=%errorlevel%"
if "%rc%"=="0" echo Ready. Rebuild and upload this S3 project. TF mode also needs the paired MODEL.BIN.
if not "%rc%"=="0" echo Failed. See error above.
if not defined PTH_NO_PAUSE pause
exit /b %rc%
:usage
echo Drop the exported _esp32 folder here. Or use select_model.cmd "path" [--sd]
if not defined PTH_NO_PAUSE pause
exit /b 2
