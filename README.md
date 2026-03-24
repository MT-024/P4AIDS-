# SCRFD Face Detection - Deep Learning Final Project

## Overview
Real-time Face Detection using **SCRFD** (Sample and Computation Redistribution for Face Detection) on **WIDERFace** dataset.

**Baseline**: [SCRFD - InsightFace](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
**Paper**: [SCRFD: Sample and Computation Redistribution for Efficient Face Detection (ICLR 2022)](https://arxiv.org/abs/2105.04714)

## Project Structure
```
DeepLearning/
├── configs/            # Model configuration files
│   └── scrfd/          # SCRFD variants (500m, 1g, 2.5g, 10g, 34g)
├── mmdet/              # Custom mmdetection modules
│   ├── apis/           # Training/testing APIs
│   ├── core/           # Core components (anchor, bbox, etc.)
│   ├── datasets/       # Dataset loaders
│   ├── models/         # Model architectures
│   ├── ops/            # Custom CUDA operators
│   └── utils/          # Utilities
├── tools/              # Training, testing, evaluation scripts
├── demo/               # Demo inference scripts
├── data/               # Dataset (gitignored)
│   └── retinaface/     # WIDERFace in SCRFD format
├── work_dirs/          # Training outputs (gitignored)
├── scripts/            # Custom utility scripts
├── notebooks/          # Analysis notebooks
└── docs/               # Documentation
```

## Setup

### 1. Environment
```bash
bash scripts/setup_env.sh
```

### 2. Data Preparation
```bash
bash scripts/download_data.sh
```

### 3. Training
```bash
# Single GPU
python tools/train.py configs/scrfd/scrfd_2.5g.py

# Multi GPU (example: 1 GPU)
CUDA_VISIBLE_DEVICES="0" PORT=29701 bash tools/dist_train.sh configs/scrfd/scrfd_2.5g.py 1

# With WandB logging
bash scripts/train.sh configs/scrfd/scrfd_2.5g.py
```

### 4. Evaluation
```bash
GPU=0 GROUP=scrfd TASK=scrfd_2.5g \
CUDA_VISIBLE_DEVICES="$GPU" python -u tools/test_widerface.py \
    ./configs/"$GROUP"/"$TASK".py \
    ./work_dirs/"$TASK"/model.pth \
    --mode 0 --out wouts
```

## WandB Logging
Project: `zaminvo-hcmut/DLFD`

All training runs are logged to Weights & Biases for experiment tracking.

## Hardware
- GPU: NVIDIA RTX 5090 (32GB VRAM)

## License
Apache License 2.0
