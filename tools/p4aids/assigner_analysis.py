"""Explain the STAL change: how many positive anchors does each face get?

ATSS (baseline) and STAL-ATSS (V26) are run on the same boxes. The boxes are
WIDERFace val faces placed on a 640x640 training input the way the training
pipeline does it (RandomSquareCrop with the config's crop ratios, then resize
to 640). Only box geometry matters for label assignment, so no model or image
pixels are needed.

Example:
    python tools/p4aids/assigner_analysis.py --n-images 1500
"""
import argparse
import json
import os.path as osp

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common as C
import style as S
from style import plt
from mmdet.core.anchor import AnchorGenerator
from mmdet.core.bbox.assigners import ATSSAssigner, StalATSSAssigner

CROP_CHOICE = [0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
BINS = [0, 8, 12, 16, 24, 32, 64, 1e9]
LABELS = ['<8', '8–12', '12–16', '16–24', '24–32', '32–64', '≥64']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-images', type=int, default=1500)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    out = C.ensure_dir(osp.join(C.RESULTS, 'assigner'))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    gen = AnchorGenerator(strides=[8, 16, 32], ratios=[1.0], scales=[1, 2],
                          base_sizes=[16, 64, 256])
    mlvl = gen.grid_anchors([(80, 80), (40, 40), (20, 20)], device=dev)
    num_level = [len(a) for a in mlvl]
    anchors = torch.cat(mlvl)
    atss = ATSSAssigner(topk=9)
    stal = StalATSSAssigner(topk=9, small_threshold=256.0, min_pos=3)

    rng = np.random.default_rng(args.seed)
    items = C.read_wider_gt(C.VAL_GT_TXT)
    order = rng.permutation(len(items))[:args.n_images]
    rows = []
    for ii in order:
        name, xywh, attrs = items[ii]
        valid = (attrs[:, 3] == 0) & (xywh[:, 2] > 0) & (xywh[:, 3] > 0)
        if not valid.any():
            continue
        w, h = Image.open(osp.join(C.VAL_IMG_DIR, name)).size
        side = min(w, h) * rng.choice(CROP_CHOICE)
        x0 = rng.uniform(min(0, w - side), max(0, w - side))
        y0 = rng.uniform(min(0, h - side), max(0, h - side))
        b = C.xywh2xyxy(xywh[valid]) - np.array([x0, y0, x0, y0])
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        inside = (cx > 0) & (cx < side) & (cy > 0) & (cy < side)
        b = b[inside] * (640.0 / side)
        if not len(b):
            continue
        gt = torch.as_tensor(b, dtype=torch.float32, device=dev)
        size = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        counts = {}
        for key, asg in (('atss', atss), ('stal', stal)):
            res = asg.assign(anchors, num_level, gt)
            inds = res.gt_inds[res.gt_inds > 0] - 1
            counts[key] = torch.bincount(inds, minlength=len(gt)).cpu().numpy()
        for g in range(len(gt)):
            rows.append(dict(size=size[g], atss=counts['atss'][g],
                             stal=counts['stal'][g]))

    df = pd.DataFrame(rows)
    df['bin'] = pd.cut(df['size'], BINS, labels=LABELS, right=False)
    g = df.groupby('bin', observed=False)
    tab = pd.DataFrame({
        'n_faces': g.size(),
        'atss_mean_pos': g.atss.mean(),
        'stal_mean_pos': g.stal.mean(),
        'atss_zero_pos': g.atss.apply(lambda s: (s == 0).mean()),
        'stal_zero_pos': g.stal.apply(lambda s: (s == 0).mean()),
        'atss_lt3_pos': g.atss.apply(lambda s: (s < 3).mean()),
        'stal_lt3_pos': g.stal.apply(lambda s: (s < 3).mean()),
    }).reset_index()
    tab.to_csv(osp.join(out, 'assigner_by_size.csv'), index=False)
    small = df['size'] < 16
    summary = dict(
        n_images=int(len(order)), n_faces=int(len(df)),
        share_small_lt16=float(small.mean()),
        atss_zero_pos_small=float((df.atss[small] == 0).mean()),
        stal_zero_pos_small=float((df.stal[small] == 0).mean()),
        atss_zero_pos_all=float((df.atss == 0).mean()),
        stal_zero_pos_all=float((df.stal == 0).mean()),
        atss_total_pos=int(df.atss.sum()), stal_total_pos=int(df.stal.sum()))
    with open(osp.join(out, 'assigner_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(tab.to_string())
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(tab))
    for ax, (col_a, col_s, title, ylab) in zip(axes, [
            ('atss_mean_pos', 'stal_mean_pos', 'Số anchor dương trung bình',
             'anchor dương / mặt'),
            ('atss_zero_pos', 'stal_zero_pos', 'Tỷ lệ mặt không có anchor dương',
             'tỷ lệ mặt')]):
        ax.bar(x - .2, tab[col_a], .4, color=S.GREY, label='ATSS (baseline)')
        ax.bar(x + .2, tab[col_s], .4, color=S.ORANGE, label='STAL (V26)')
        ax.set_xticks(x)
        ax.set_xticklabels(tab.bin.astype(str), rotation=30)
        ax.set(xlabel='Kích thước mặt trên ảnh 640×640 (px)',
               ylabel=ylab)
        ax.set_title(title, loc='left')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(frameon=False, ncol=2, loc='upper left')
    S.save(fig, osp.join(out, 'assigner_by_size.png'))


if __name__ == '__main__':
    main()
