@echo off
setlocal

echo ========================================================
echo   Building Standalone DiabetesPredictor (.exe)
echo ========================================================

if not exist ".venv\Scripts\pyinstaller.exe" (
    echo PyInstaller not found in .venv. Installing...
    ".venv\Scripts\pip.exe" install pyinstaller
    if errorlevel 1 (
        echo Failed to install PyInstaller.
        exit /b 1
    )
)

".venv\Scripts\pyinstaller.exe" --noconfirm --clean DiabetesPredictor.spec
if errorlevel 1 (
    echo Build failed!
    exit /b 1
)

echo.
echo Build succeeded!
echo Standalone app location: dist\DiabetesPredictor\DiabetesPredictor.exe
endlocal
