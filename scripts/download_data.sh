#!/bin/bash
# Download and prepare WIDERFace dataset for SCRFD
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${PROJECT_DIR}/data/retinaface"

echo "=== Downloading WIDERFace Dataset ==="
echo "Target directory: ${DATA_DIR}"

mkdir -p "${DATA_DIR}"/{train/images,val/images,gt}

# Option 1: Using huggingface-cli (recommended)
if command -v huggingface-cli &> /dev/null || pip install -q huggingface_hub; then
    echo "[1/3] Downloading from HuggingFace..."
    python3 << 'PYEOF'
import os
from huggingface_hub import hf_hub_download, snapshot_download

data_dir = os.environ.get("DATA_DIR", "data/retinaface")

print("Downloading WIDERFace dataset...")
snapshot_download(
    repo_id="CUHK-CSE/wider_face",
    repo_type="dataset",
    local_dir=os.path.join(data_dir, "raw"),
    local_dir_use_symlinks=False
)
print("Download complete!")
PYEOF
else
    echo "Please install huggingface_hub: pip install huggingface_hub"
    exit 1
fi

echo ""
echo "[2/3] Preparing annotation files..."
echo "NOTE: You may need to download SCRFD-format annotations (labelv2.txt) from:"
echo "  https://drive.google.com/file/d/1UW3KoApOhusyqSHX96yEDRYiNkd3Iv3Z/view"
echo "Place them in: ${DATA_DIR}/"

echo ""
echo "[3/3] Expected data structure:"
echo "  ${DATA_DIR}/"
echo "  ├── train/"
echo "  │   ├── images/"
echo "  │   └── labelv2.txt"
echo "  ├── val/"
echo "  │   ├── images/"
echo "  │   └── labelv2.txt"
echo "  └── gt/"
echo "      └── *.mat"

echo ""
echo "=== Data preparation complete ==="
