@echo off
setlocal

cd /d "%~dp0"

set "MAIN_SCRIPT=%~dp0main.py"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "VENV_PYW=%~dp0.venv\Scripts\pythonw.exe"
set "IMPORT_CHECK=import PyQt5,pandas,numpy,scipy,statsmodels,linearmodels,docx,matplotlib,openpyxl"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "%IMPORT_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        if exist "%VENV_PYW%" (
            start "" "%VENV_PYW%" "%MAIN_SCRIPT%"
        ) else (
            start "" "%VENV_PY%" "%MAIN_SCRIPT%"
        )
        exit /b 0
    )
)

where pyw >nul 2>nul
if not errorlevel 1 (
    py -c "%IMPORT_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        start "" pyw "%MAIN_SCRIPT%"
        exit /b 0
    )
)

where pythonw >nul 2>nul
if not errorlevel 1 (
    python -c "%IMPORT_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        start "" pythonw "%MAIN_SCRIPT%"
        exit /b 0
    )
)

where py >nul 2>nul
if not errorlevel 1 (
    py -c "%IMPORT_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        start "" py "%MAIN_SCRIPT%"
        exit /b 0
    )
)

where python >nul 2>nul
if not errorlevel 1 (
    python -c "%IMPORT_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        start "" python "%MAIN_SCRIPT%"
        exit /b 0
    )
)

echo Unable to find a usable Python interpreter with the required startup dependencies.
echo Tried:
echo   1. "%VENV_PY%"
echo   2. pyw / pythonw
echo   3. py
echo   4. python
echo.
echo If needed, install project dependencies first and try again.
pause
exit /b 1
