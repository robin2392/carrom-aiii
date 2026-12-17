@echo off
setlocal EnableExtensions

REM Save caller working directory and switch to project root so relative paths (data/, models/, configs/) resolve
pushd "%~dp0" >nul

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo.
    echo [ERROR] Project virtual environment not found at:
    echo   "%VENV_PY%"
    echo.
    echo Run first-time setup from PowerShell in the project folder:
    echo   powershell -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
    echo.
    popd >nul
    if "%~1"=="" pause
    exit /b 1
)

"%VENV_PY%" -u "%~dp0play.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

popd >nul

if "%~1"=="" pause

exit /b %EXIT_CODE%
