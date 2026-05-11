@echo off
cd /d "%~dp0"
echo ============================================
echo  SpeckleStack 1.3.0  --  PyInstaller build
echo ============================================
echo.
pyinstaller SpeckleStack.spec --noconfirm
if %errorlevel% neq 0 (
    echo.
    echo *** BUILD FAILED ***
    pause
    exit /b 1
)
echo.
echo ============================================
echo  Build complete.
echo  Output: dist\SpeckleStack 1.3.0\
echo ============================================
pause
