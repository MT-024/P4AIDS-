"""Error analysis on WIDERFace val from saved detections.

Which faces does the detector miss? Recall is broken down by face size and by
the WIDERFace attributes (blur, occlusion, pose, illumination, expression).
It also records which FPN level (stride 8/16/32) found each face, which is
how the model splits the work across scales.

Example:
    python tools/p4aids/analyze_errors.py --tag v26_e80 --thr 0.5
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import pandas as pd
from PIL import Image

import wider_io as C
import style as S
from style import plt

SIZE_BINS = [0, 10, 20, 40, 80, 160, 1e9]
SIZE_LABELS = ['<10', '10–20', '20–40', '40–80', '80–160', '≥160']
IN_BINS = [0, 8, 16, 32, 64, 128, 256, 1e9]
IN_LABELS = ['<8', '8–16', '16–32', '32–64', '64–128', '128–256', '≥256']
_SCALE = {}


def input_scale(name, size=640):
    """Resize factor of the test pipeline (fit in size x size, keep ratio)."""
    if name not in _SCALE:
        w, h = Image.open(osp.join(C.VAL_IMG_DIR, name)).size
        _SCALE[name] = size / max(w, h)
    return _SCALE[name]


ATTR_LEVELS = {
    'blur': ['rõ', 'mờ vừa', 'mờ nặng'],
    'occlusion': ['không che', 'che một phần', 'che nhiều'],
    'pose': ['chính diện', 'nghiêng/bất thường'],
    'illumination': ['bình thường', 'cực đoan'],
    'expression': ['bình thường', 'phóng đại'],
}
ATTR_VI = {'blur': 'Độ mờ', 'occlusion': 'Che khuất', 'pose': 'Tư thế',
           'illumination': 'Chiếu sáng', 'expression': 'Biểu cảm'}


def load_preds(tag):
    with np.load(osp.join(C.ROOT, 'work_dirs', 'p4aids_preds',
                          f'{tag}.npz')) as npz:
        z = {k: npz[k] for k in npz.files}  # decompress each array once
    ends = np.cumsum(z['counts'])
    starts = ends - z['counts']
    out = {}
    for n, s, e in zip(z['names'], starts, ends):
        out[str(n)] = (z['boxes'][s:e], z['scores'][s:e], z['levels'][s:e])
    return out


def build_table(preds, thr, iou=0.5):
    rows, fp = [], 0
    n_det = 0
    for name, gt_xywh, attrs in C.read_wider_gt(C.VAL_GT_TXT):
        if name not in preds:
            continue
        boxes, scores, levels = preds[name]
        keep = scores >= thr
        boxes, scores, levels = boxes[keep], scores[keep], levels[keep]
        valid = (attrs[:, 3] == 0) & (gt_xywh[:, 2] > 0) & (gt_xywh[:, 3] > 0)
        gt = C.xywh2xyxy(gt_xywh[valid])
        at = attrs[valid]
        hit, tp = C.greedy_match(gt, boxes, scores, iou)
        fp += int((~tp).sum())
        n_det += len(scores)
        size = np.sqrt(gt_xywh[valid, 2] * gt_xywh[valid, 3])
        sc = input_scale(name)
        for g in range(len(gt)):
            rows.append(dict(
                image=name, size=size[g], size_in=size[g] * sc,
                hit=hit[g] >= 0,
                level=int(levels[hit[g]]) if hit[g] >= 0 else -1,
                blur=at[g, 0], expression=at[g, 1], illumination=at[g, 2],
                occlusion=at[g, 4], pose=at[g, 5]))
    df = pd.DataFrame(rows)
    df['size_bin'] = pd.cut(df['size'], SIZE_BINS, labels=SIZE_LABELS,
                            right=False)
    df['in_bin'] = pd.cut(df['size_in'], IN_BINS, labels=IN_LABELS,
                          right=False)
    return df, fp, n_det


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--thr', type=float, default=0.5)
    args = p.parse_args()
    out = C.ensure_dir(osp.join(C.RESULTS, 'errors'))
    preds = load_preds(args.tag)

    # Operating points: recall/precision for several score thresholds.
    ops = []
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        d, fp, n = build_table(preds, thr)
        tp = int(d.hit.sum())
        ops.append(dict(thr=thr, recall=tp / len(d), precision=tp / max(n, 1),
                        tp=tp, fp=fp, n_gt=len(d)))
    pd.DataFrame(ops).to_csv(osp.join(out, f'{args.tag}_operating_points.csv'),
                             index=False)

    df, fp, n_det = build_table(preds, args.thr)
    df.to_csv(osp.join(out, f'{args.tag}_gt_table.csv.gz'), index=False)
    summary = dict(tag=args.tag, thr=args.thr, n_gt=len(df),
                   recall=float(df.hit.mean()), n_det=n_det, fp=fp,
                   precision=float((n_det - fp) / max(n_det, 1)))

    by_size = df.groupby('size_bin', observed=False).agg(
        n=('hit', 'size'), recall=('hit', 'mean')).reset_index()
    by_size.to_csv(osp.join(out, f'{args.tag}_recall_by_size.csv'), index=False)

    attr_rows = []
    for a, labels in ATTR_LEVELS.items():
        for v, lab in enumerate(labels):
            sub = df[df[a] == v]
            if len(sub):
                attr_rows.append(dict(attribute=a, value=v, label=lab,
                                      n=len(sub), recall=sub.hit.mean(),
                                      median_size=sub['size'].median()))
    by_attr = pd.DataFrame(attr_rows)
    by_attr.to_csv(osp.join(out, f'{args.tag}_recall_by_attr.csv'), index=False)

    # Attribute effect with size held fixed: recall per (size bin, value).
    ctrl = []
    for a in ['blur', 'occlusion', 'pose']:
        g = df.groupby(['size_bin', a], observed=False).hit.agg(['mean', 'size'])
        g = g.reset_index().rename(columns={a: 'value', 'mean': 'recall',
                                            'size': 'n'})
        g['attribute'] = a
        ctrl.append(g)
    ctrl = pd.concat(ctrl)
    ctrl.to_csv(osp.join(out, f'{args.tag}_recall_size_x_attr.csv'), index=False)

    by_in = df.groupby('in_bin', observed=False).agg(
        n=('hit', 'size'), recall=('hit', 'mean')).reset_index()
    by_in.to_csv(osp.join(out, f'{args.tag}_recall_by_input_size.csv'),
                 index=False)
    lvl = df[df.hit].groupby(['in_bin', 'level'], observed=False).size()
    lvl = lvl.unstack(fill_value=0)
    lvl.to_csv(osp.join(out, f'{args.tag}_level_by_size.csv'))

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bars = ax.bar(by_size.size_bin.astype(str), by_size.recall, color=S.BLUE,
                  width=.62)
    for b, r, n in zip(bars, by_size.recall, by_size.n):
        ax.text(b.get_x() + b.get_width() / 2, r + .02, f'{r:.2f}',
                ha='center', fontweight='bold')
        ax.text(b.get_x() + b.get_width() / 2, .04, f'n={n:,}', ha='center',
                color='white', fontsize=9)
    ax.set(ylim=(0, 1.1), xlabel='Kích thước mặt √(w·h) trên ảnh gốc (px)',
           ylabel=f'Recall (score ≥ {args.thr})')
    ax.set_title('Recall theo kích thước khuôn mặt', loc='left')
    S.save(fig, osp.join(out, f'{args.tag}_recall_by_size.png'))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, a in zip(axes, ['blur', 'occlusion', 'pose']):
        g = ctrl[ctrl.attribute == a]
        for v, lab in enumerate(ATTR_LEVELS[a]):
            s = g[(g.value == v) & (g.n >= 30)]
            ax.plot(s.size_bin.astype(str), s.recall, marker='o', lw=2,
                    label=lab, color=[S.TEAL, S.ORANGE, S.RED][v])
        ax.set_title(ATTR_VI[a], loc='left')
        ax.set_xlabel('Kích thước (px)')
        ax.tick_params(axis='x', rotation=30)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Recall')
    if float(os.environ.get('P4AIDS_FIG_SCALE', '1')) == 1:
        fig.suptitle('Recall theo thuộc tính, cùng nhóm kích thước '
                     '(nhóm n ≥ 30)', x=0.01, y=1.06, ha='left',
                     fontweight='bold')
    S.save(fig, osp.join(out, f'{args.tag}_recall_attr_by_size.png'))

    frac = lvl.div(lvl.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bottom = np.zeros(len(frac))
    for li, col in enumerate(frac.columns):
        ax.bar(frac.index.astype(str), frac[col], bottom=bottom, width=.62,
               color=S.LEVEL_COLORS[int(col)],
               label=f'stride {[8, 16, 32][int(col)]}')
        bottom += frac[col].to_numpy()
    ax.set(ylim=(0, 1), xlabel='Kích thước mặt trên ảnh đầu vào 640 (px)',
           ylabel='Tỷ lệ trong số mặt được phát hiện')
    ax.set_title('Mức FPN nào phát hiện khuôn mặt?', loc='left')
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    S.save(fig, osp.join(out, f'{args.tag}_level_by_size.png'))

    with open(osp.join(out, f'{args.tag}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(by_size.to_string())
    print(by_attr.to_string())


if __name__ == '__main__':
    main()
