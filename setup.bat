@echo off
setlocal enabledelayedexpansion
cd /d %~dp0

REM ====================================================================
REM DevNet Financial Fraud Detection System - Windows Setup Script
REM ====================================================================

echo.
echo ====================================================================
echo DevNet Financial Fraud Detection System - Windows Setup
echo ====================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    REM Try py command (Windows Python Launcher)
    py --version >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ERROR] Python is not installed or not added to PATH
        echo Please install Python 3.7 or higher from https://www.python.org/downloads/
        echo Make sure to check "Add Python to PATH" during installation
        pause
        exit /b 1
    ) else (
        set PYTHON_CMD=py
        echo [INFO] Detected Python version using py launcher
        py --version
    )
) else (
    set PYTHON_CMD=python
    echo [INFO] Detected Python version
    python --version
)

REM Check Python version >= 3.7
for /f "tokens=2 delims= " %%i in ('%PYTHON_CMD% --version') do set PY_VER=%%i
for /f "tokens=1,2 delims=." %%a in ("%PY_VER%") do (
    set PY_MAJOR=%%a
    set PY_MINOR=%%b
)
if %PY_MAJOR% LSS 3 (
    echo [ERROR] Python 3.7 or higher is required.
    pause
    exit /b 1
)
if %PY_MAJOR%==3 if %PY_MINOR% LSS 7 (
    echo [ERROR] Python 3.7 or higher is required.
    pause
    exit /b 1
)

REM Check if pip is available
%PYTHON_CMD% -m pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] pip is not installed or not available
    echo Please reinstall Python or manually install pip
    pause
    exit /b 1
)

echo [INFO] Detected pip version
%PYTHON_CMD% -m pip --version

REM Set virtual environment name
set VENV_NAME=.venv

echo.
echo [Step 1/6] Creating virtual environment %VENV_NAME%
echo ====================================================================

if exist "%VENV_NAME%" (
    echo [WARNING] Virtual environment %VENV_NAME% already exists
    set /p choice=Do you want to delete existing environment and recreate? (y/N)
    if /i "%choice%"=="y" (
        echo [INFO] Deleting existing virtual environment...
        rmdir /s /q "%VENV_NAME%"
        echo [INFO] Creating virtual environment...
        %PYTHON_CMD% -m venv %VENV_NAME%
        if %errorlevel% neq 0 (
            echo [ERROR] Failed to create virtual environment
            pause
            exit /b 1
        )
    ) else (
        echo [INFO] Using existing virtual environment
    )
) else (
    echo [INFO] Creating virtual environment...
    %PYTHON_CMD% -m venv %VENV_NAME%
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
)

:activate_env
echo.
echo [Step 2/6] Activating virtual environment
echo ====================================================================

call "%VENV_NAME%\Scripts\activate.bat"
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment
    pause
    exit /b 1
)

REM Reset PYTHON_CMD to ensure use of venv Python
set PYTHON_CMD=python

REM Confirm virtual environment activation
%PYTHON_CMD% -c "import sys; print(sys.executable)" | findstr /i "%VENV_NAME%" >nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not using virtual environment interpreter
    pause
    exit /b 1
)

echo [INFO] Virtual environment activated

echo.
echo [Step 3/6] Upgrading pip and configuring Tsinghua mirror
echo ====================================================================

echo [INFO] Configuring pip to use Tsinghua University mirror...
%PYTHON_CMD% -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple 2>nul
if %errorlevel% neq 0 (
    echo [WARNING] Failed to configure pip mirror, using default source
)
%PYTHON_CMD% -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn 2>nul
if %errorlevel% neq 0 (
    echo [WARNING] Failed to configure trusted host, continuing installation
)

%PYTHON_CMD% -m pip install --upgrade pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple
if %errorlevel% neq 0 (
    echo [WARNING] pip upgrade failed, continuing with current version
)

echo.
echo [Step 4/6] Detecting GPU and installing appropriate PyTorch version
echo ====================================================================

REM Initialize variables
set GPU_DETECTED=0
set CUDA_VERSION=none

echo [INFO] Checking for NVIDIA GPU...
nvidia-smi >nul 2>&1
if !errorlevel! equ 0 (
    echo [INFO] NVIDIA GPU detected

    echo [INFO] Checking for CUDA toolkit...
    nvcc --version >nul 2>&1
    if !errorlevel! equ 0 (
        echo [INFO] CUDA toolkit detected

        REM Create temp file to check CUDA version
        nvcc --version > temp_cuda.txt 2>&1

        findstr "12.1" temp_cuda.txt >nul 2>&1
        if !errorlevel! equ 0 (
            set GPU_DETECTED=1
            set CUDA_VERSION=12.1
            echo [INFO] Detected CUDA version: 12.1
        ) else (
            findstr "11.8" temp_cuda.txt >nul 2>&1
            if !errorlevel! equ 0 (
                set GPU_DETECTED=1
                set CUDA_VERSION=11.8
                echo [INFO] Detected CUDA version: 11.8
            ) else (
                findstr "11.7" temp_cuda.txt >nul 2>&1
                if !errorlevel! equ 0 (
                    set GPU_DETECTED=1
                    set CUDA_VERSION=11.7
                    echo [INFO] Detected CUDA version: 11.7
                ) else (
                    echo [WARNING] Unsupported CUDA version detected
                    set GPU_DETECTED=0
                    set CUDA_VERSION=unsupported
                )
            )
        )

        REM Clean up temp file
        if exist temp_cuda.txt del temp_cuda.txt
    ) else (
        echo [WARNING] CUDA toolkit not found
        set GPU_DETECTED=0
    )
) else (
    echo [INFO] No NVIDIA GPU detected
    set GPU_DETECTED=0
)

echo.
echo [INFO] Determining PyTorch installation strategy...
echo [INFO] GPU Detection Result: GPU_DETECTED=!GPU_DETECTED!, CUDA_VERSION=!CUDA_VERSION!

REM Install PyTorch based on detection results
if !GPU_DETECTED!==1 (
    if "!CUDA_VERSION!"=="12.1" (
        echo [INFO] Installing PyTorch with CUDA 12.1 support from Tsinghua mirror...
        %PYTHON_CMD% -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    ) else if "!CUDA_VERSION!"=="11.8" (
        echo [INFO] Installing PyTorch with CUDA 11.8 support from Tsinghua mirror...
        %PYTHON_CMD% -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    ) else if "!CUDA_VERSION!"=="11.7" (
        echo [INFO] Installing PyTorch with CUDA 11.7 support from Tsinghua mirror...
        %PYTHON_CMD% -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    ) else (
        echo [INFO] Installing PyTorch CPU version from Tsinghua mirror...
        %PYTHON_CMD% -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    )
) else (
    echo [INFO] Installing PyTorch CPU version from Tsinghua mirror...
    %PYTHON_CMD% -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
)

if !errorlevel! neq 0 (
    echo [ERROR] PyTorch installation failed
    echo [ERROR] Please check your internet connection and try again
    echo [ERROR] You can also try manual installation using:
    echo [ERROR] python -m pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    pause
    exit /b 1
)

echo.
echo [INFO] Verifying PyTorch installation...
%PYTHON_CMD% -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())" 2>nul
if !errorlevel! neq 0 (
    echo [ERROR] PyTorch installation verification failed
    echo [ERROR] PyTorch was installed but cannot be imported
    echo [ERROR] This might be due to compatibility issues
    pause
    exit /b 1
)

echo [SUCCESS] PyTorch installation verified successfully
echo.
echo [INFO] Final device configuration:
%PYTHON_CMD% -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" 2>nul

echo.
echo [Step 5/6] Installing project dependencies
echo ====================================================================

if not exist "requirements.txt" (
    echo [ERROR] requirements.txt file not found
    echo Please make sure to run this script from the project root directory
    pause
    exit /b 1
)

echo [INFO] Installing dependencies from Tsinghua mirror...
%PYTHON_CMD% -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo [Step 6/6] Creating necessary directory structure
echo ====================================================================

echo [INFO] Creating project directories...
if not exist "dataset" mkdir dataset
if not exist "model" mkdir model
if not exist "results" mkdir results
if not exist "dataset\svm_data" mkdir dataset\svm_data
if not exist "uploads" mkdir uploads
if not exist "temp" mkdir temp
if not exist "temp\tasks" mkdir temp\tasks
if not exist "logs" mkdir logs

echo [INFO] Directory structure created successfully

echo.
echo ====================================================================
echo Environment setup completed!
echo ====================================================================
echo.
echo Virtual environment name is %VENV_NAME%
echo.
echo Usage instructions:
echo 1. Activate virtual environment - %VENV_NAME%\Scripts\activate.bat
echo 2. Deactivate virtual environment - deactivate
echo.
echo Quick start (Web Application):
echo 1. Start Web application - python app.py
echo 2. Open browser - http://127.0.0.1:5000
echo 3. Upload dataset files through web interface
echo 4. Monitor detection progress in real-time
echo.
echo Quick start (Command Line):
echo 1. Put dataset files in dataset\ directory
echo 2. Run complete pipeline - python auto_fraud_detection.py dataset\your_data.csv
echo 3. Check results in results\ directory
echo.
echo Verify installation:
%PYTHON_CMD% -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
echo.

REM Create activation script
echo @echo off > activate_env.bat
echo call "%%~dp0%VENV_NAME%\Scripts\activate.bat" >> activate_env.bat
echo echo Virtual environment activated, ready to use the project! >> activate_env.bat

echo [INFO] Created activate_env.bat shortcut activation script
echo.
echo Press any key to exit...
pause >nul
