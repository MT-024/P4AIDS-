#!/bin/bash
# Setup environment for SCRFD Face Detection
# Hardware: RTX 5090 (32GB VRAM)
set -e

echo "=== Setting up SCRFD environment ==="

# 1. Install PyTorch (CUDA 12.x for RTX 5090)
echo "[1/5] Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install core build dependencies
echo "[2/5] Installing build dependencies..."
pip install "numpy<2" "cython<3" 

# 3. Install mmcv
echo "[3/5] Installing mmcv..."
# Note: mmcv-full is often used for mmdet 2.x
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html 2>/dev/null || \
pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu124/torch2.6/index.html 2>/dev/null || \
pip install mmcv

# 4. Install mmpycocotools with no-build-isolation (to use the already installed numpy/cython)
echo "[4/5] Installing mmpycocotools..."
pip install --no-build-isolation mmpycocotools

# 5. Install mmdet and other dependencies
echo "[5/5] Installing mmdet and others..."
cd "$(dirname "$0")/.."
pip install -r requirements/optional.txt
pip install -r requirements/runtime.txt
pip install -v --no-build-isolation -e . --config-settings editable_mode=compat
pip install wandb opencv-python-headless scipy terminaltables tqdm

echo "=== Environment setup complete ==="
echo "Run 'python -c \"import mmdet; print(mmdet.__version__)\"' to verify."
