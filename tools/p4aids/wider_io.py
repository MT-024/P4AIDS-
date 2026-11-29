"""Paths and pure-NumPy helpers for WIDERFace (no PyTorch import)."""
import os
import os.path as osp

import numpy as np

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
DATA_RAW = osp.join(ROOT, 'data', 'raw')
VAL_IMG_DIR = osp.join(DATA_RAW, 'WIDER_val', 'images')
VAL_GT_TXT = osp.join(DATA_RAW, 'wider_face_split', 'wider_face_val_bbx_gt.txt')
TRAIN_GT_TXT = osp.join(DATA_RAW, 'wider_face_split',
                        'wider_face_train_bbx_gt.txt')
VAL_MAT_DIR = osp.join(ROOT, 'data', 'retinaface', 'val', 'gt')
RESULTS = os.environ.get('P4AIDS_RESULTS',
                         osp.join(ROOT, 'results', 'p4aids'))

ATTR_NAMES = ['blur', 'expression', 'illumination', 'invalid', 'occlusion',
              'pose']


def read_wider_gt(path):
    """Parse wider_face_{train,val}_bbx_gt.txt.

    Returns a list of (relative image path, boxes (N,4) xywh, attrs (N,6)).
    Attribute columns follow ATTR_NAMES.
    """
    out = []
    with open(path) as f:
        lines = [ln.strip() for ln in f]
    i = 0
    while i < len(lines):
        name = lines[i]
        n = int(lines[i + 1])
        rows = lines[i + 2:i + 2 + max(n, 1)]
        i += 2 + max(n, 1)
        arr = np.array([list(map(int, r.split()[:10])) for r in rows[:n]],
                       dtype=np.int64).reshape(-1, 10)
        out.append((name, arr[:, :4].astype(np.float32), arr[:, 4:10]))
    return out


def iou_matrix(a, b):
    """IoU between x1y1x2y2 boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def greedy_match(gt_xyxy, det_xyxy, det_scores, iou_thr=0.5):
    """Match detections (sorted by score) to GT one-to-one.

    Returns (gt_hit index of matched detection or -1, det_is_tp bool).
    """
    order = np.argsort(-det_scores)
    gt_hit = -np.ones(len(gt_xyxy), dtype=np.int64)
    tp = np.zeros(len(det_xyxy), dtype=bool)
    if len(gt_xyxy) == 0 or len(det_xyxy) == 0:
        return gt_hit, tp
    ious = iou_matrix(det_xyxy, gt_xyxy)
    for d in order:
        cand = np.where((ious[d] >= iou_thr) & (gt_hit < 0))[0]
        if len(cand):
            g = cand[np.argmax(ious[d, cand])]
            gt_hit[g] = d
            tp[d] = True
    return gt_hit, tp


def xywh2xyxy(b):
    b = np.asarray(b, dtype=np.float32).copy()
    b[:, 2] += b[:, 0]
    b[:, 3] += b[:, 1]
    return b


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
