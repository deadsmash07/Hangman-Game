#!/usr/bin/env python3
"""
Vast.ai Setup Script for GRU + Interval-1 Hangman Training
Run this script to set up the environment and verify PyTorch installation
"""

import os
import torch
import subprocess
import sys

def check_pytorch():
    """Check PyTorch installation as per Vast.ai docs"""
    print("=== PyTorch Environment Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("WARNING: CUDA not available!")
    print()
 
def setup_directories():
    """Create Vast.ai recommended directory structure"""
    print("=== Setting up Vast.ai Directory Structure ===")
    
    directories = [
        '/workspace/data/dataset',
        '/workspace/checkpoints',
        '/workspace/plots', 
        '/workspace/pickle'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created: {directory}")
    
    print("Directory structure ready!")
    print()

def check_disk_space():
    """Check available disk space"""
    print("=== Disk Space Check ===")
    try:
        result = subprocess.run(['df', '-h', '/workspace'], capture_output=True, text=True)
        print(result.stdout)
    except:
        print("Could not check disk space")
    print()

def verify_dataset():
    """Check if dataset files exist"""
    print("=== Dataset Verification ===")
    dataset_files = [
        '/workspace/data/dataset/words_250000_train.txt',
        '/workspace/data/dataset/words_not_contained.txt'
    ]
    
    for file_path in dataset_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024**2
            print(f"✅ {file_path} ({size:.1f} MB)")
        else:
            print(f"❌ {file_path} - NOT FOUND")
    print()

def install_requirements():
    """Install required packages"""
    print("=== Installing Requirements ===")
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements_gru.txt'], check=True)
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
    print()

def main():
    """Main setup function"""
    print("🚀 Vast.ai GRU + Interval-1 Setup")
    print("=" * 50)
    
    # Check PyTorch (as per Vast.ai docs)
    check_pytorch()
    
    # Setup directories
    setup_directories()
    
    # Check disk space
    check_disk_space()
    
    # Verify dataset
    verify_dataset()
    
    # Install requirements
    install_requirements()
    
    print("✅ Setup complete!")
    print()
    print("Next steps:")
    print("1. Upload your dataset to /workspace/data/dataset/")
    print("2. Run: python gru_interval1_training.py")
    print("3. Monitor training with: watch -n 1 nvidia-smi")
    print("4. Download model from /workspace/checkpoints/ when done")

if __name__ == '__main__':
    main()
