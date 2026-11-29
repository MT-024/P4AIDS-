"""Render the slide tables as PNG in the deck's style (navy header row).

Numbers come from results/p4aids/*.json, except the W&B training metrics,
which only exist in the training logs. Example:
    python tools/p4aids/slide_tables.py
"""
import json
import os.path as osp

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import wider_io as C  # noqa: E402

NAVY = '#0B2E6B'
INK = '#1F2D3D'
LINE = '#C9D6E8'
HIGHLIGHT = '#E8F1FC'
OUT = osp.join(C.ROOT, 'results', 'p4aids_slides', 'tables')
SRC = osp.join(C.ROOT, 'results', 'p4aids')


def load(*p):
    with open(osp.join(SRC, *p)) as f:
        return json.load(f)


def vn(x, nd=3):
    return f'{x:.{nd}f}'.replace('.', ',')


def table(name, header, rows, col_w, bold_rows=(), note=None, fs=17):
    """Draw a simple table. ``col_w`` are relative column widths."""
    total = sum(col_w)
    xs = [sum(col_w[:i]) / total for i in range(len(col_w) + 1)]
    n = len(rows) + 1
    row_h = 0.62
    fig_w = 0.55 * total
    fig_h = row_h * n + (0.45 if note else 0.05)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, fig_h)
    ax.axis('off')
    top = fig_h - 0.02
    ax.add_patch(plt.Rectangle((0, top - row_h), 1, row_h, color=NAVY,
                               lw=0))
    for r in range(n):
        y = top - (r + 0.5) * row_h
        cells = header if r == 0 else rows[r - 1]
        if r > 0 and (r - 1) in bold_rows:
            ax.add_patch(plt.Rectangle((0, top - (r + 1) * row_h), 1, row_h,
                                       color=HIGHLIGHT, lw=0))
        for c, txt in enumerate(cells):
            left = c == 0
            x = xs[c] + 0.012 if left else xs[c + 1] - 0.012
            ax.text(x, y, txt, ha='left' if left else 'right', va='center',
                    fontsize=fs, family=['Calibri', 'DejaVu Sans'],
                    color='white' if r == 0 else INK,
                    fontweight='bold' if r == 0 or (r - 1) in bold_rows
                    else 'normal')
        if r > 0:
            yl = top - (r + 1) * row_h
            ax.plot([0, 1], [yl, yl], color=LINE, lw=1)
    if note:
        ax.text(0, 0.18, note, fontsize=fs - 4, color='#5A6B7D',
                family=['Calibri', 'DejaVu Sans'], style='italic')
    fig.savefig(osp.join(OUT, f'{name}.png'), transparent=True)
    plt.close(fig)
    print('wrote', name, f'{fig_w:.1f}x{fig_h:.1f} in')


def main():
    C.ensure_dir(OUT)
    b = load('benchmark', 'benchmark.json')['variants']
    table('variants',
          ['Biến thể', 'mAP', 'Recall', 'Tham số', 'GFLOPs', 'Độ trễ'],
          [['Baseline (SCRFD-10G)', '0,626', '0,697',
            f"{vn(b['baseline']['params_m'], 2)} M",
            vn(b['baseline']['gflops_640'], 1),
            f"{vn(b['baseline']['ms_640'], 1)} ms"],
           ['SE', '0,623', '0,696', f"{vn(b['scrfd_se']['params_m'], 2)} M",
            vn(b['scrfd_se']['gflops_640'], 1),
            f"{vn(b['scrfd_se']['ms_640'], 1)} ms"],
           ['V26', '0,670', '0,747', f"{vn(b['scrfd_v26']['params_m'], 2)} M",
            vn(b['scrfd_v26']['gflops_640'], 1),
            f"{vn(b['scrfd_v26']['ms_640'], 1)} ms"]],
          [5.2, 1.6, 1.6, 2.0, 1.8, 2.1], bold_rows=(2,),
          note='mAP, recall: VOC trên tập val, epoch 80 (W&B). '
               'Độ trễ: RTX 3050 Laptop, 640×640, batch 1.')

    e80 = load('eval', 'v26_e80.json')
    table('wider',
          ['Mô hình', 'Epoch', 'Easy', 'Medium', 'Hard'],
          [['SCRFD-10G (bài báo gốc)', '640', '0,952', '0,939', '0,831'],
           ['V26 (nhóm), 640', '80', vn(e80['ap_easy']), vn(e80['ap_medium']),
            vn(e80['ap_hard'])],
           ['V26 (nhóm), 960', '80',
            *[vn(load('eval', 'v26_e80_s960.json')[k])
              for k in ('ap_easy', 'ap_medium', 'ap_hard')]]],
          [5.6, 1.5, 1.6, 1.8, 1.6], bold_rows=(1,))

    rows = []
    for tag, res, nms in (('v26_e80', '640', '0,45'),
                          ('v26_e80_s960', '960', '0,45'),
                          ('v26_e80_s1280', '1280', '0,45'),
                          ('v26_e80_nms030', '640', '0,30'),
                          ('v26_e80_nms060', '640', '0,60')):
        d = load('eval', f'{tag}.json')
        ms = b['scrfd_v26'][f'ms_{res}']
        rows.append([res, nms, vn(d['ap_easy']), vn(d['ap_medium']),
                     vn(d['ap_hard']), f'{vn(ms, 1)} ms'])
    table('infer', ['Độ phân giải', 'NMS IoU', 'Easy', 'Medium', 'Hard',
                    'Độ trễ'], rows, [2.6, 2.0, 1.6, 1.8, 1.6, 2.0],
          bold_rows=(1,))

    pg = load('explain', 'v26_e80_pointing_game.json')

    def cell(m, s):
        d = pg[m]['by_stride'].get(str(s))
        return vn(d['acc'], 2) if d else '--'

    table('pointing', ['Phương pháp', 'stride 8', 'stride 16', 'stride 32',
                       'Tất cả'],
          [['Ngẫu nhiên', '--', '--', '--', vn(pg['chance'], 2)]] +
          [[lab, cell(m, 8), cell(m, 16), cell(m, 32), vn(pg[m]['acc'], 2)]
           for m, lab in (('gradcam', 'Grad-CAM'), ('hirescam', 'HiResCAM'),
                          ('occlusion', 'Che khuất'))],
          [3.4, 1.8, 1.9, 1.9, 1.7], bold_rows=(2, 3),
          note=f"{pg['gradcam']['n']} phát hiện ngẫu nhiên (che khuất: "
               f"{pg['occlusion']['n']}), điểm ≥ 0,5")

    import pandas as pd
    ops = pd.read_csv(osp.join(SRC, 'errors', 'v26_e80_operating_points.csv'))
    table('thresholds', ['Ngưỡng', 'Recall', 'Precision', 'Đúng', 'Sai'],
          [[vn(r.thr, 1), vn(r.recall), vn(r.precision),
            f'{r.tp:,}'.replace(',', '.'), f'{r.fp:,}'.replace(',', '.')]
           for r in ops.itertuples()],
          [1.7, 1.7, 2.0, 1.8, 1.6], bold_rows=(2,))


if __name__ == '__main__':
    main()
