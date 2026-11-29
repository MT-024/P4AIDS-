"""Collect every eval JSON into one table and draw the per-epoch curve.

Example:
    python tools/p4aids/summarize_evals.py
"""
import glob
import json
import os.path as osp
import re

import pandas as pd

import common as C
import style as S
from style import plt


def main():
    rows = []
    for p in glob.glob(osp.join(C.RESULTS, 'eval', '*.json')):
        with open(p) as f:
            rows.append(json.load(f))
    df = pd.DataFrame(rows).sort_values('tag')
    cols = ['tag', 'scale', 'nms_iou', 'ap_easy', 'ap_medium', 'ap_hard',
            'ms_per_img_median']
    df[cols].to_csv(osp.join(C.RESULTS, 'eval', 'all_evals.csv'), index=False)
    print(df[cols].to_string(index=False))

    ep = df[df.tag.str.match(r'v26_e\d+$')].copy()
    if len(ep):
        ep['epoch'] = ep.tag.map(lambda t: int(re.findall(r'\d+$', t)[0]))
        ep = ep.sort_values('epoch')
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for col, lab, c in (('ap_easy', 'Easy', S.TEAL),
                            ('ap_medium', 'Medium', S.BLUE),
                            ('ap_hard', 'Hard', S.NAVY)):
            ax.plot(ep.epoch, ep[col], marker='o', lw=2, color=c, label=lab)
            last = ep.iloc[-1]
            ax.text(last.epoch + 1.5, last[col], f'{last[col]:.3f}', va='center',
                    color=c, fontweight='bold')
        ax.set(xlabel='Epoch', ylabel='AP (WIDERFace val, 640)',
               xlim=(5, 90))
        ax.set_title('SCRFD-V26: AP theo epoch', loc='left')
        ax.legend(frameon=False, loc='lower right')
        S.save(fig, osp.join(C.RESULTS, 'eval', 'v26_ap_by_epoch.png'))


if __name__ == '__main__':
    main()
