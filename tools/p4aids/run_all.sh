#!/bin/bash
# Reproduce every number and figure of the P4AIDS report.
# Run from DeepLearning/. Needs the data layout described in README.md
# (section "P4AIDS") and the V26 checkpoints in work_dirs/scrfd_v26/.
set -e
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=${PY:-python}
CFG=configs/scrfd/scrfd_v26.py
CK=work_dirs/scrfd_v26

$PY tools/p4aids/eda.py
$PY tools/p4aids/benchmark.py            # run with the GPU otherwise idle
$PY tools/p4aids/assigner_analysis.py --n-images 1500

# Official Easy/Medium/Hard AP for every saved V26 checkpoint
for e in 10 20 30 40 50 60 70 80; do
  $PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_$e.pth --tag v26_e$e
done
# Our AP code against the official per-image code, on 300 images per subset
$PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_80.pth --tag v26_e80 --reuse --check 300
# Same metric as the W&B training logs (VOC mAP over all valid faces)
$PY tools/p4aids/voc_map.py --tag v26_e80
# Inference settings on the final checkpoint, one change at a time
$PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_80.pth --tag v26_e80_s960 --scale 960
$PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_80.pth --tag v26_e80_s1280 --scale 1280
$PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_80.pth --tag v26_e80_nms030 --nms-iou 0.30
$PY tools/p4aids/eval_widerface.py $CFG $CK/epoch_80.pth --tag v26_e80_nms060 --nms-iou 0.60
$PY tools/p4aids/summarize_evals.py

$PY tools/p4aids/analyze_errors.py --tag v26_e80 --thr 0.5
$PY tools/p4aids/explain.py $CFG $CK/epoch_80.pth --tag v26_e80
$PY tools/p4aids/make_numbers.py
