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

## P4AIDS: evaluation, explanation and error analysis

Branch `p4aids` adds the analysis used in the Programming for AI & Data Science report (`report/main.tex`).
All scripts live in `tools/p4aids/` and write JSON, CSV and figures to `results/p4aids/`.

| Script | What it does |
|---|---|
| `eda.py` | WIDERFace statistics (face sizes, faces per image, attributes) and a picture of the training augmentation |
| `eval_widerface.py` | Official Easy/Medium/Hard AP on WIDERFace val for one checkpoint; saves every detection |
| `wider_ap.py` | Vectorised Easy/Medium/Hard AP with the official rules (`--check` compares it with the official code) |
| `voc_map.py` | VOC mAP over all valid faces, the metric logged to W&B during training |
| `summarize_evals.py` | One table of all evaluations and the AP-per-epoch curve |
| `benchmark.py` | Parameters, FLOPs and GPU latency of the baseline, SE and V26 configs |
| `assigner_analysis.py` | Positive anchors per face under ATSS vs STAL (explains the V26 label assignment) |
| `explain.py` | Grad-CAM per FPN level, occlusion sensitivity for one detection, pointing game |
| `analyze_errors.py` | Recall by face size and by WIDER attributes, FPN level per face size |
| `make_numbers.py` | Writes `report/numbers.tex` so the report tables come straight from the result files |
| `run_all.sh` | Runs everything above in order |

Data layout expected by the scripts:

```
data/raw/WIDER_val/images/...                 # from WIDER_val.zip
data/raw/wider_face_split/wider_face_{train,val}_bbx_gt.txt
data/retinaface/val/gt/wider_{easy,medium,hard,face}_val.mat
work_dirs/scrfd_v26/epoch_{10..80}.pth        # V26 checkpoints
```

Tested with Python 3.10, PyTorch 1.12.1+cu113 and mmcv-full 1.7.0 on an RTX 3050 laptop GPU.
