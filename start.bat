@echo off
rem Start ContextIQ on Windows. Extra options are passed to run.py.
cd /d "%~dp0"

py -3 -c "import sys" >nul 2>nul
if errorlevel 1 goto use_python
py -3 run.py %*
goto finished

:use_python
python run.py %*

:finished
if errorlevel 1 goto failed
exit /b 0

:failed
set "CODE=%errorlevel%"
echo.
echo ContextIQ stopped with an error. It needs Python 3.9 or newer.
pause
exit /b %CODE%
