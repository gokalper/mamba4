#!/bin/bash
set -e

echo "Starting Mamba-4 Remote Environment Setup..."

# 1. Core ML Dependencies
echo "Installing PyTorch & TileLang..."
pip install pybind11
pip install tilelang torch torchvision torchaudio einops transformers

# 2. CUDA Bindings (Needed for some Triton/TileLang compilation hooks)
echo "Installing NVIDIA CUDA bindings..."
pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cupti-cu12

# 3. Fix missing libcuda.so loader issues common on fresh Ubuntu/CUDA instances
echo "Refreshing the linker cache (requires sudo)..."
sudo /sbin/ldconfig

# Note on Cutlass (Mamba-3 & Mamba-4 Autoregressive Generation):
# The cutlass C++ python bindings are only required if you call model.step() 
# for single-token autoregressive generation. For massive parallel training 
# and running test_mamba4_recall.py (model.forward), both Mamba-3 and Mamba-4 
# use native TileLang/Triton kernels instead. 
#
# If you need to generate tokens, uncomment and run the following to build cutlass:
# echo "Building Cutlass bindings..."
# cd ../cutlass/python  # (Or wherever your cutlass submodule is located)
# python setup.py install
# cd ../../mamba
echo "python test_mamba4_recall.py"
