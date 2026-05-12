#!/bin/bash
# ================================================================
# Adaptive Fraud Detection System - Mac/Linux Startup Script
# ================================================================

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored messages
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Display title
echo
echo "========================================================"
echo "  Adaptive Fraud Detection System Web App Launcher"
echo "========================================================"
echo

# Check operating system
OS=$(uname -s)
print_info "Detected operating system: $OS"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        print_error "Python not found. Please ensure Python 3.x is properly installed."
        exit 1
    else
        PYTHON_CMD="python"
    fi
else
    PYTHON_CMD="python3"
fi

print_info "Detected Python version:"
$PYTHON_CMD --version

# Check if Python version meets requirements
PYTHON_VERSION=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
REQUIRED_VERSION="3.7"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    print_error "Python version too low. Python 3.7 or higher is required."
    exit 1
fi

# Check if pip is available
if ! command -v pip3 &> /dev/null; then
    if ! command -v pip &> /dev/null; then
        print_error "pip not found. Please ensure pip is properly installed."
        exit 1
    else
        PIP_CMD="pip"
    fi
else
    PIP_CMD="pip3"
fi

# Check if virtual environment exists
if [ -f "venv/bin/activate" ]; then
    print_info "Virtual environment found, activating..."
    source venv/bin/activate
    print_success "Virtual environment activated"
elif [ -f ".venv/bin/activate" ]; then
    print_info "Virtual environment found, activating..."
    source .venv/bin/activate
    print_success "Virtual environment activated"
else
    print_warning "Virtual environment not found, using system Python"
    print_warning "Recommend running ./setup.sh to create virtual environment for better dependency management"
fi

echo

# Check necessary files
if [ ! -f "requirements.txt" ]; then
    print_error "requirements.txt file not found"
    exit 1
fi

if [ ! -f "app.py" ]; then
    print_error "app.py file not found"
    exit 1
fi

if [ ! -f "config/system_config.yaml" ]; then
    print_warning "Configuration file config/system_config.yaml not found"
    print_info "System will use default configuration"
fi

# Check Python dependencies
print_info "Checking Python dependencies..."
if ! $PYTHON_CMD -c "import flask" &> /dev/null; then
    print_warning "Flask not detected, installing dependencies..."
    $PIP_CMD install -r requirements.txt
    if [ $? -ne 0 ]; then
        print_error "Failed to install dependencies"
        exit 1
    fi
    print_success "Dependencies installation completed"
else
    print_info "Flask is installed, skipping dependency check"
fi

echo

# Create necessary directories
print_info "Creating necessary directories..."
mkdir -p uploads
mkdir -p temp/tasks
mkdir -p logs
mkdir -p results
mkdir -p model

print_success "Directory creation completed"

echo
echo "========================================================"
echo "  Starting Web Application..."
echo "========================================================"
echo

# Set environment variables
export FLASK_APP=app.py
export FLASK_ENV=development

# Check if port is occupied
PORT=5000
if command -v lsof &> /dev/null; then
    if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null ; then
        print_warning "Port $PORT is already in use. Please close the program using this port or modify the port setting in the configuration file."
    fi
fi

# Start application
print_info "Starting Adaptive Fraud Detection System..."
print_info "Please visit the displayed address in your browser"
print_info "Press Ctrl+C to stop the server"
echo

# Capture interrupt signal
trap 'echo; print_info "Stopping server..."; exit 0' INT

$PYTHON_CMD app.py

# If application exits abnormally
if [ $? -ne 0 ]; then
    echo
    print_error "Application failed to start, error code: $?"
    echo
    print_info "Suggestions to check:"
    echo "1. Python environment is correctly configured"
    echo "2. All dependencies are installed"
    echo "3. Configuration file is correct"
    echo "4. Port 5000 is not occupied by other programs"
    echo
fi

echo
print_info "Application stopped"
echo
