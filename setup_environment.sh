#!/bin/bash
# Setup script for Matryoshka SAE training environment

echo "Setting up Matryoshka SAE environment..."

# Create necessary directories
mkdir -p outputs
mkdir -p activation_cache

# Install requirements
echo "Installing Python requirements..."
pip install -r requirements.txt

# Install package in development mode
echo "Installing msae package..."
pip install -e .

# Run tests to verify installation
echo "Running tests to verify installation..."
python run_tests.py

if [ $? -eq 0 ]; then
    echo "Setup complete! All tests passed."
    echo ""
    echo "To start training, run:"
    echo "  python train_msae_gemma.py"
    echo ""
    echo "For a quick test with less data:"
    echo "  python train_msae_gemma.py --debug"
else
    echo "ERROR: Tests failed. Please check the error messages above."
    exit 1
fi
