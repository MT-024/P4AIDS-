"""Evaluate one checkpoint on WIDERFace val with the official Easy/Medium/Hard
protocol and save every detection for the later analysis scripts.

Example:
    python tools/p4aids/eval_widerface.py configs/scrfd/scrfd_v26.py \
        work_dirs/scrfd_v26/epoch_80.pth --tag v26_e80 --scale 640
"""
import argparse
import json
import os.path as osp
import time

import cv2
import numpy as np
import torch

import common as C
from wider_ap import check_against_official, wider_ap


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('checkpoint')
    p.add_argument('--tag', required=True, help='name of this run')
    p.add_argument('--scale', type=int, default=640)
    p.add_argument('--score-thr', type=float, default=0.02)
    p.add_argument('--nms-iou', type=float, default=0.45)
    p.add_argument('--limit', type=int, default=0, help='debug: first N images')
    p.add_argument('--reuse', action='store_true',
                   help='score saved detections instead of running the model')
    p.add_argument('--check', type=int, default=0,
                   help='also compare with the official per-image code on N images')
    return p.parse_args()


def load_npz(tag):
    with np.load(osp.join(C.ROOT, 'work_dirs', 'p4aids_preds',
                          f'{tag}.npz')) as npz:
        z = {k: npz[k] for k in npz.files}  # decompress each array once
    ends = np.cumsum(z['counts'])
    pred = {}
    for name, s, e in zip(z['names'], ends - z['counts'], ends):
        b, sc = z['boxes'][s:e], z['scores'][s:e]
        event, fname = str(name).split('/')
        pred.setdefault(event, {})[osp.splitext(fname)[0]] = np.concatenate(
            [b[:, :2], b[:, 2:] - b[:, :2], sc[:, None]], axis=1)
    return pred


def main():
    args = parse_args()
    out = C.ensure_dir(osp.join(C.RESULTS, 'eval'))
    if args.reuse:
        path = osp.join(out, f'{args.tag}.json')
        metrics = dict(tag=args.tag, scale=args.scale, nms_iou=args.nms_iou)
        if osp.exists(path):
            with open(path) as f:
                metrics = json.load(f)
        pred = load_npz(args.tag)
        score(pred, metrics, args, out)
        return
    model = C.load_model(args.config, args.checkpoint, scale=args.scale)
    items = C.read_wider_gt(C.VAL_GT_TXT)
    if args.limit:
        items = items[:args.limit]

    pred = {}
    names, boxes, scores, levels, counts = [], [], [], [], []
    times = []
    for k, (name, _, _) in enumerate(items):
        img = cv2.imread(osp.join(C.VAL_IMG_DIR, name))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        det = C.detect(model, img, args.score_thr, args.nms_iou)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        event, fname = name.split('/')
        b = det['boxes'].copy()
        xywh = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2],
                               det['scores'][:, None]], axis=1)
        pred.setdefault(event, {})[osp.splitext(fname)[0]] = xywh
        names.append(name)
        boxes.append(det['boxes'])
        scores.append(det['scores'])
        levels.append(det['level'])
        counts.append(len(det['scores']))
        if (k + 1) % 500 == 0:
            print(f'{k + 1}/{len(items)} images, '
                  f'{1000 * np.median(times):.1f} ms/img')

    run_dir = C.ensure_dir(osp.join(C.ROOT, 'work_dirs', 'p4aids_preds'))
    np.savez_compressed(
        osp.join(run_dir, f'{args.tag}.npz'), names=np.array(names),
        counts=np.array(counts), boxes=np.concatenate(boxes),
        scores=np.concatenate(scores), levels=np.concatenate(levels))

    metrics = dict(tag=args.tag, config=args.config,
                   checkpoint=args.checkpoint, scale=args.scale,
                   score_thr=args.score_thr, nms_iou=args.nms_iou,
                   n_images=len(items),
                   ms_per_img_median=1000 * float(np.median(times[10:] or times)))
    with open(osp.join(out, f'{args.tag}.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    if not args.limit:
        score(pred, metrics, args, out)


def score(pred, metrics, args, out):
    aps = wider_ap(pred, C.VAL_MAT_DIR, 0.5)
    metrics.update(ap_easy=aps[0], ap_medium=aps[1], ap_hard=aps[2])
    if args.check:
        worst, n = check_against_official(pred, C.VAL_MAT_DIR, args.check)
        metrics.update(official_check_images=n, official_check_max_diff=worst)
    with open(osp.join(out, f'{args.tag}.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
