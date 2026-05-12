@echo off
REM ================================================================
REM Adaptive Fraud Detection System - Windows Startup Script
REM ================================================================

echo.
echo ========================================================
echo   Adaptive Fraud Detection System Web App Launcher
echo ========================================================
echo.

REM Set console encoding to UTF-8
chcp 65001 >nul

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please ensure Python is installed and added to PATH.
    echo.
    pause
    exit /b 1
)

echo [INFO] Detected Python version:
python --version

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment found, activating...
    call venv\Scripts\activate.bat
    echo [INFO] Virtual environment activated
) else (
    echo [WARNING] Virtual environment not found, using system Python
    echo [SUGGESTION] Run setup.bat to create virtual environment for better dependency management
)

echo.

REM Check dependency file
if not exist "requirements.txt" (
    echo [ERROR] requirements.txt file not found
    pause
    exit /b 1
)

REM Check main application file
if not exist "app.py" (
    echo [ERROR] app.py file not found
    pause
    exit /b 1
)

REM Check configuration file
if not exist "config\system_config.yaml" (
    echo [WARNING] Configuration file config\system_config.yaml not found
    echo [INFO] System will use default configuration
)

echo [INFO] Checking Python dependencies...
pip list | findstr "Flask" >nul
if %errorlevel% neq 0 (
    echo [WARNING] Flask not detected, installing dependencies...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [INFO] Dependencies installation completed
) else (
    echo [INFO] Flask is installed, skipping dependency check
)

echo.
echo [INFO] Creating necessary directories...
if not exist "uploads" mkdir uploads
if not exist "temp" mkdir temp
if not exist "temp\tasks" mkdir temp\tasks
if not exist "logs" mkdir logs
if not exist "results" mkdir results
if not exist "model" mkdir model

echo [INFO] Directory creation completed

echo.
echo ========================================================
echo   Starting Web Application...
echo ========================================================
echo.

REM Set Flask environment variables
set FLASK_APP=app.py
set FLASK_ENV=development

REM Start application
echo [INFO] Starting Adaptive Fraud Detection System...
echo [INFO] Please visit the displayed address in your browser
echo [INFO] Press Ctrl+C to stop the server
echo.

python app.py

REM If application exits abnormally
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application failed to start, error code: %errorlevel%
    echo.
    echo [SUGGESTIONS] Please check:
    echo 1. Python environment is correctly configured
    echo 2. All dependencies are installed
    echo 3. Configuration file is correct
    echo 4. Port 5000 is not occupied by other programs
    echo.
)

echo.
echo [INFO] Application stopped
echo.
pause
