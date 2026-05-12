#!/bin/bash

# ====================================================================
# DevNet Financial Fraud Detection System - macOS/Linux Setup Script
# ====================================================================

set -e  # Exit on error

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print functions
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

print_header() {
    echo ""
    echo "===================================================================="
    echo "$1"
    echo "===================================================================="
    echo ""
}

# Main function
main() {
    print_header "DevNet Financial Fraud Detection System - macOS/Linux Setup"

    # Check operating system
    if [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macOS"
        print_info "Detected operating system: macOS"
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        OS="Linux"
        print_info "Detected operating system: Linux"
    else
        print_error "Unsupported operating system: $OSTYPE"
        exit 1
    fi

    # Check if Python is installed
    if ! command -v python3 &> /dev/null; then
        print_error "Python3 is not installed"
        if [[ "$OS" == "macOS" ]]; then
            print_info "Please install Python3:"
            print_info "1. Using Homebrew: brew install python3"
            print_info "2. Download from: https://www.python.org/downloads/"
        else
            print_info "Please install Python3:"
            print_info "Ubuntu/Debian: sudo apt-get install python3 python3-pip python3-venv"
            print_info "CentOS/RHEL: sudo yum install python3 python3-pip"
        fi
        exit 1
    fi

    print_info "Detected Python version:"
    python3 --version

    # Check if pip is available
    if ! command -v pip3 &> /dev/null; then
        print_error "pip3 is not installed"
        if [[ "$OS" == "macOS" ]]; then
            print_info "Please install pip3: python3 -m ensurepip --upgrade"
        else
            print_info "Please install pip3: sudo apt-get install python3-pip (Ubuntu/Debian)"
        fi
        exit 1
    fi

    print_info "Detected pip version:"
    pip3 --version

    # Set virtual environment name
    VENV_NAME=".venv"

    print_header "Step 1/6: Creating virtual environment: $VENV_NAME"

    # Check if virtual environment already exists
    if [ -d "$VENV_NAME" ]; then
        print_warning "Virtual environment $VENV_NAME already exists"
        read -p "Do you want to delete existing environment and recreate? (y/N): " choice
        case "$choice" in
            y|Y )
                print_info "Deleting existing virtual environment..."
                rm -rf "$VENV_NAME"
                ;;
            * )
                print_info "Using existing virtual environment"
                ;;
        esac
    fi

    if [ ! -d "$VENV_NAME" ]; then
        print_info "Creating virtual environment..."
        if ! python3 -m venv "$VENV_NAME"; then
            print_error "Failed to create virtual environment"
            exit 1
        fi
        print_success "Virtual environment created successfully"
    fi

    print_header "Step 2/6: Activating virtual environment"

    if [ -f "$VENV_NAME/bin/activate" ]; then
        source "$VENV_NAME/bin/activate"
        print_success "Virtual environment activated"
    else
        print_error "Cannot find activation script $VENV_NAME/bin/activate"
        exit 1
    fi

    print_header "Step 3/6: Upgrading pip and configuring Tsinghua mirror"

    # Configure pip to use Tsinghua mirror
    print_info "Configuring pip to use Tsinghua University mirror..."
    if ! pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple 2>/dev/null; then
        print_warning "Failed to configure pip mirror, using default source"
    fi
    if ! pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn 2>/dev/null; then
        print_warning "Failed to configure pip trusted host, continuing installation"
    fi

    if pip install --upgrade pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple; then
        print_success "pip/setuptools/wheel upgrade completed"
    else
        print_warning "pip upgrade failed, continuing with current version"
    fi

    print_header "Step 4/6: Detecting GPU and installing appropriate PyTorch version"

    GPU_DETECTED=0
    CUDA_VERSION="none"
    PYTORCH_INSTALL_CMD=""

    # Detect NVIDIA GPU and CUDA
    if [[ "$OS" == "Linux" ]] && command -v nvidia-smi &> /dev/null; then
        GPU_DETECTED=1
        print_info "NVIDIA GPU detected"

        # Detect CUDA version
        if command -v nvcc &> /dev/null; then
            print_info "CUDA toolkit detected, checking version..."
            CUDA_VERSION=$(nvcc --version | grep "release" | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p')
            print_info "Detected CUDA version: $CUDA_VERSION"

            # Select PyTorch installation command based on CUDA version
            case "$CUDA_VERSION" in
                "12.1")
                    print_info "Installing PyTorch with CUDA 12.1 support..."
                    PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
                    ;;
                "11.8")
                    print_info "Installing PyTorch with CUDA 11.8 support..."
                    PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
                    ;;
                "11.7")
                    print_info "Installing PyTorch with CUDA 11.7 support..."
                    PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117"
                    ;;
                *)
                    print_warning "Unsupported CUDA version: $CUDA_VERSION"
                    print_info "Installing PyTorch CPU version..."
                    PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
                    ;;
            esac
        else
            print_warning "CUDA toolkit not found, will install CPU version"
            GPU_DETECTED=0
        fi
    elif [[ "$OS" == "macOS" ]] && [[ $(uname -m) == "arm64" ]]; then
        print_info "Apple Silicon Mac detected - PyTorch will use Metal Performance Shaders"
        PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio"
    else
        print_info "No NVIDIA GPU detected or unsupported platform"
    fi

    # If no specific installation command is set, use CPU version
    if [ -z "$PYTORCH_INSTALL_CMD" ]; then
        print_info "Installing PyTorch CPU version..."
        PYTORCH_INSTALL_CMD="pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    fi

    # Execute PyTorch installation
    if ! $PYTORCH_INSTALL_CMD; then
        print_error "PyTorch installation failed"
        exit 1
    fi

    print_success "PyTorch installation completed"

    print_header "Step 5/6: Installing project dependencies"

    if [ ! -f "requirements.txt" ]; then
        print_error "requirements.txt file not found"
        print_info "Please make sure to run this script from the project root directory"
        exit 1
    fi

    print_info "Installing project dependencies..."
    print_info "Installing dependencies from Tsinghua mirror..."
    if ! pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple; then
        print_error "Failed to install dependencies"
        exit 1
    fi
    print_success "Dependencies installation completed"

    print_header "Step 6/6: Creating necessary directory structure"

    print_info "Creating project directories..."
    mkdir -p dataset
    mkdir -p model
    mkdir -p results
    mkdir -p dataset/svm_data
    mkdir -p uploads
    mkdir -p temp/tasks
    mkdir -p logs
    print_success "Directory structure created successfully"

    print_header "Environment setup completed!"

    echo "Virtual environment name: $VENV_NAME"
    echo ""
    echo "Usage instructions:"
    echo "1. Activate virtual environment: source $VENV_NAME/bin/activate"
    echo "2. Deactivate virtual environment: deactivate"
    echo ""
    echo "Quick start (Web Application):"
    echo "1. Start Web application: python app.py"
    echo "2. Open browser: http://127.0.0.1:5000"
    echo "3. Upload dataset files through web interface"
    echo "4. Monitor detection progress in real-time"
    echo ""
    echo "Quick start (Command Line):"
    echo "1. Put dataset files in dataset/ directory"
    echo "2. Run complete pipeline: python auto_fraud_detection.py dataset/your_data.csv"
    echo "3. Check results in results/ directory"
    echo ""
    echo "Verify installation:"
    python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'MPS available: {torch.backends.mps.is_available() if hasattr(torch.backends, \"mps\") else False}')"
    echo ""

    # Create activation script
    cat > activate_env.sh << 'EOF'
#!/bin/bash
source .venv/bin/activate
echo "Virtual environment activated, ready to use the project!"
EOF

    if chmod +x activate_env.sh; then
        print_success "Created activate_env.sh shortcut activation script"
    else
        print_warning "Cannot set activation script permissions, please run manually: chmod +x activate_env.sh"
    fi

    echo ""
    print_success "Environment setup completed! Please run 'source $VENV_NAME/bin/activate' to activate virtual environment"
}

# Run main function
main "$@"
