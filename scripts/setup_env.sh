#!/bin/bash
# Setup environment for SCRFD Face Detection
# Hardware: RTX 5090 (32GB VRAM)
set -e

echo "=== Setting up SCRFD environment ==="

# 1. Install PyTorch (CUDA 12.x for RTX 5090)
echo "[1/5] Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install mmcv
echo "[2/5] Installing mmcv..."
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html 2>/dev/null || \
pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html 2>/dev/null || \
pip install mmcv

# 3. Install mmdet (from source)
echo "[3/5] Installing mmdet from source..."
cd "$(dirname "$0")/.."
pip install -r requirements/build.txt
pip install -v -e .

# 4. Install WandB
echo "[4/5] Installing WandB..."
pip install wandb

# 5. Install additional dependencies
echo "[5/5] Installing additional dependencies..."
pip install opencv-python-headless
pip install scipy
pip install terminaltables
pip install tqdm
pip install mmpycocotools

echo "=== Environment setup complete ==="
echo "Run 'python -c \"import mmdet; print(mmdet.__version__)\"' to verify."
