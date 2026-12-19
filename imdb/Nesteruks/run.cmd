@echo off
setlocal
if "%~1"=="" if exist "%~dp0.venv\Scripts\pythonw.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "import PySide6" >nul 2>&1
    if not errorlevel 1 (
        start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0app.py"
        exit /b 0
    )
)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %*
) else if exist "%~dp0.runtime\python.exe" (
    "%~dp0.runtime\python.exe" "%~dp0run.py" %*
) else (
    python "%~dp0run.py" %*
)
set "projectExitCode=%errorlevel%"
if not "%projectExitCode%"=="0" (
    echo.
    echo The command failed. Read the error above. Run run.cmd check for diagnostics.
    pause
)
exit /b %projectExitCode%
