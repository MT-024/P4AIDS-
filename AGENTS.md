# Repository Guidelines

## Project Structure

This repository trains and evaluates SCRFD face detectors on WIDERFace. The local MMDetection package lives in `mmdet/`. Look in `mmdet/models/detectors/scrfd.py` and `mmdet/models/dense_heads/scrfd_head.py` for the detector and head, and in `mmdet/datasets/` for dataset loaders and pipelines. Put model variants in `configs/scrfd/` and shared configuration in `configs/_base_/`. Training and evaluation entry points live in `tools/`, image and webcam demos in `demo/`, and setup and data helpers in `scripts/`.

## Setup and Local Commands

Run commands from `DeepLearning/`. Use a virtual environment with compatible PyTorch, CUDA, and MMCV builds. Check the version guard in `mmdet/__init__.py` before using `scripts/setup_env.sh`. The guard declares MMCV 1.1.5 through 1.8, and the script can select MMCV 2.x.

- `python -m pip install -r requirements/build.txt`, then `python -m pip install -v -e .` installs the local package in editable mode after its build dependencies.
- `bash scripts/download_data.sh` fetches raw WIDERFace data. Prepare the images and `labelv2.txt` for each split under `data/retinaface/` as specified by the selected config.
- `python tools/print_config.py configs/scrfd/scrfd_2.5g.py` displays the resolved config.
- `python tools/train.py configs/scrfd/scrfd_2.5g.py` starts single-GPU training.
- `python tools/test_widerface.py configs/scrfd/scrfd_2.5g.py CHECKPOINT --out wouts` evaluates a trained checkpoint. Place the evaluation ground truth in `val/gt/` beside the validation annotations.

## Python Style and Testing

Use four-space indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Follow the isort and YAPF settings in `setup.cfg`. Flake8 is listed in `requirements/tests.txt`.

Install test dependencies with `python -m pip install -r requirements/tests.txt` and run `python -m pytest` for pytest and xdoctest examples. The repository has no dedicated test suite or configured coverage threshold. Name new test files and functions `test_*`. For detection changes, run the affected demo or WIDERFace evaluation and record the config, checkpoint, and result.

## Commits and Pull Requests

Git history contains a single commit, `baseline`. Use short, descriptive commit subjects. In PRs, summarize the change, link related issues where applicable, and report validation commands and results. Attach a sample output for visible demo changes. Keep datasets, checkpoints, generated outputs, and credentials out of Git. Supply Weights & Biases credentials through the local environment.
