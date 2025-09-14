#!/bin/bash

# LLaMA-Factory Training Script
# Usage: ./train.sh [config_file]

set -e  # Exit on error

# Default configuration
DEFAULT_CONFIG="configs/llama3_lora_sft.yaml"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if llamafactory-cli is available
check_llamafactory() {
    if ! command -v llamafactory-cli &> /dev/null; then
        print_error "llamafactory-cli not found. Installing LLaMA-Factory..."
        uv add llamafactory[torch,metrics]

        # Check again
        if ! command -v llamafactory-cli &> /dev/null; then
            print_error "Failed to install llamafactory-cli. Please install manually:"
            echo "uv add llamafactory[torch,metrics]"
            exit 1
        fi
    fi
    print_status "llamafactory-cli found"
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."
    mkdir -p saves logs data configs
    print_status "Directories created"
}

# Validate configuration file
validate_config() {
    local config_file=$1

    if [[ ! -f "$config_file" ]]; then
        print_error "Configuration file not found: $config_file"
        print_status "Available configurations:"
        ls -la configs/*.yaml 2>/dev/null || echo "No YAML files found in configs/"
        exit 1
    fi

    print_status "Using configuration: $config_file"
}

# Check GPU availability
check_gpu() {
    if command -v nvidia-smi &> /dev/null; then
        print_status "GPU detected:"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1
    else
        print_warning "No GPU detected. Training will use CPU (very slow)"
    fi
}

# Main training function
run_training() {
    local config_file=$1

    print_status "Starting training with configuration: $config_file"
    print_status "Command: llamafactory-cli train $config_file"

    # Log the start time
    echo "Training started at: $(date)" > logs/training.log

    # Run the training command
    llamafactory-cli train "$config_file" 2>&1 | tee -a logs/training.log

    local exit_code=${PIPESTATUS[0]}

    if [[ $exit_code -eq 0 ]]; then
        print_status "Training completed successfully!"
        echo "Training completed at: $(date)" >> logs/training.log
    else
        print_error "Training failed with exit code: $exit_code"
        echo "Training failed at: $(date)" >> logs/training.log
        exit $exit_code
    fi
}

# Parse command line arguments
parse_args() {
    local config_file="${1:-$DEFAULT_CONFIG}"

    # Handle help flag
    if [[ "$1" == "-h" || "$1" == "--help" ]]; then
        cat << EOF
LLaMA-Factory Training Script

Usage: $0 [config_file]

Arguments:
    config_file    Path to YAML configuration file (default: $DEFAULT_CONFIG)

Options:
    -h, --help     Show this help message

Examples:
    $0                                    # Use default config
    $0 configs/llama3_lora_sft.yaml      # Use specific config
    $0 configs/llama3_qlora_sft.yaml     # Use QLoRA config

Available configurations:
EOF
        ls -1 configs/*.yaml 2>/dev/null | sed 's/^/    /' || echo "    No YAML files found in configs/"
        exit 0
    fi

    echo "$config_file"
}

# Main execution
main() {
    print_status "LLaMA-Factory Training Script"
    print_status "=============================="

    # Parse arguments
    local config_file
    config_file=$(parse_args "$@")

    # Pre-flight checks
    check_llamafactory
    create_directories
    validate_config "$config_file"
    check_gpu

    # Confirm before starting
    echo
    read -p "Start training with $config_file? [y/N]: " -n 1 -r
    echo

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        run_training "$config_file"
    else
        print_status "Training cancelled"
        exit 0
    fi
}

# Run main function with all arguments
main "$@"