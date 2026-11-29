"""VOC-style mAP over all valid val faces, the metric logged during training
(``evaluation = dict(metric='mAP')`` with RetinaFaceDataset). Used to check
that our inference reproduces the numbers recorded in W&B.

Example:
    python tools/p4aids/voc_map.py --tag v26_e80
"""
import argparse
import json
import os.path as osp

import numpy as np

import wider_io as C
import sys
sys.path.insert(0, C.ROOT)
from mmdet.core import eval_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    args = p.parse_args()
    with np.load(osp.join(C.ROOT, 'work_dirs', 'p4aids_preds',
                          f'{args.tag}.npz')) as npz:
        z = {k: npz[k] for k in npz.files}
    ends = np.cumsum(z['counts'])
    det = {str(n): np.concatenate([z['boxes'][s:e], z['scores'][s:e, None]], 1)
           for n, s, e in zip(z['names'], ends - z['counts'], ends)}
    results, anns = [], []
    for name, xywh, attrs in C.read_wider_gt(C.VAL_GT_TXT):
        bad = (attrs[:, 3] == 1) | (xywh[:, 2] <= 0) | (xywh[:, 3] <= 0)
        boxes = C.xywh2xyxy(xywh)
        results.append([det[name].astype(np.float32)])
        anns.append(dict(bboxes=boxes[~bad], labels=np.zeros((~bad).sum(), int),
                         bboxes_ignore=boxes[bad],
                         labels_ignore=np.zeros(bad.sum(), int)))
    mean_ap, res = eval_map(results, anns, iou_thr=0.5, dataset=['face'],
                            logger='silent')
    out = dict(tag=args.tag, voc_map=float(mean_ap),
               recall_at_all_dets=float(res[0]['recall'][-1]))
    path = osp.join(C.RESULTS, 'eval', f'{args.tag}_vocmap.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
