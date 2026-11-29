"""WIDERFace data overview and a picture of the training-time preprocessing.

Reads only the annotation files (train + val) and, for the augmentation
figure, one val image. Example:
    python tools/p4aids/eda.py
"""
import json
import os.path as osp

import cv2
import mmcv
import numpy as np
import pandas as pd
from scipy.io import loadmat

import common as C
import style as S
from style import plt
from mmdet.datasets.pipelines import Compose


def frame(path, split):
    rows, n_faces = [], []
    for name, xywh, attrs in C.read_wider_gt(path):
        n_faces.append(len(xywh))
        for b, a in zip(xywh, attrs):
            rows.append(dict(split=split, w=b[2], h=b[3], blur=a[0],
                             expression=a[1], illumination=a[2], invalid=a[3],
                             occlusion=a[4], pose=a[5]))
    df = pd.DataFrame(rows)
    df['size'] = np.sqrt(df.w.clip(lower=0) * df.h.clip(lower=0))
    return df, np.array(n_faces)


def setting_counts():
    out = {}
    for s in ['easy', 'medium', 'hard']:
        m = loadmat(osp.join(C.VAL_MAT_DIR, f'wider_{s}_val.mat'))
        out[s] = int(sum(len(x[0]) for ev in m['gt_list'] for x in ev[0]))
    return out


def augmentation_figure(path_out):
    cfg = mmcv.Config.fromfile(osp.join(C.ROOT, 'configs', 'scrfd',
                                        'scrfd_v26.py'))
    steps = [t for t in cfg.train_pipeline
             if t['type'] in ('RandomSquareCrop', 'Resize', 'RandomFlip',
                              'PhotoMetricDistortion')]
    pipe = Compose(steps)
    items = C.read_wider_gt(C.VAL_GT_TXT)
    name, xywh, attrs = next(it for it in items
                             if 'Parade' in it[0] and 15 <= len(it[1]) <= 40)
    img = cv2.imread(osp.join(C.VAL_IMG_DIR, name)).astype(np.float32)
    boxes = C.xywh2xyxy(xywh[attrs[:, 3] == 0])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(img[..., ::-1].astype(np.uint8))
    for b in boxes:
        axes[0].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0],
                                        b[3] - b[1], fill=False, color='lime',
                                        lw=1))
    axes[0].set_title(f'Ảnh gốc {img.shape[1]}×{img.shape[0]}', loc='left')
    np.random.seed(3)
    import random
    random.seed(3)
    for ax in axes[1:]:
        r = dict(img=img.copy(), img_fields=['img'], bbox_fields=['gt_bboxes'],
                 gt_bboxes=boxes.copy(), gt_labels=np.zeros(len(boxes), np.int64),
                 img_shape=img.shape, ori_shape=img.shape)
        r = pipe(r)
        ax.imshow(np.clip(r['img'], 0, 255)[..., ::-1].astype(np.uint8))
        for b in r['gt_bboxes']:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                       fill=False, color='lime', lw=1))
        ax.set_title(f'Sau tăng cường: {len(r["gt_bboxes"])} mặt, 640×640',
                     loc='left')
    for ax in axes:
        ax.axis('off')
    S.save(fig, path_out)


def main():
    out = C.ensure_dir(osp.join(C.RESULTS, 'eda'))
    tr, ntr = frame(C.TRAIN_GT_TXT, 'train')
    va, nva = frame(C.VAL_GT_TXT, 'val')
    df = pd.concat([tr, va])
    valid = df[(df.invalid == 0) & (df.w > 0) & (df.h > 0)]
    stats = dict(
        train_images=int(len(ntr)), val_images=int(len(nva)),
        train_faces=int(len(tr)), val_faces=int(len(va)),
        invalid_faces=int((df.invalid == 1).sum()),
        zero_size_faces=int(((df.w <= 0) | (df.h <= 0)).sum()),
        faces_per_image_median={'train': float(np.median(ntr)),
                                'val': float(np.median(nva))},
        faces_per_image_max={'train': int(ntr.max()), 'val': int(nva.max())},
        size_quantiles={s: valid[valid.split == s]['size']
                        .quantile([.1, .25, .5, .75, .9]).round(1).tolist()
                        for s in ['train', 'val']},
        share_lt16px={s: float((valid[valid.split == s]['size'] < 16).mean())
                      for s in ['train', 'val']},
        val_setting_faces=setting_counts(),
    )
    attr = {}
    for a in ['blur', 'occlusion', 'pose', 'illumination', 'expression']:
        attr[a] = valid.groupby('split')[a].value_counts(normalize=True) \
            .round(4).unstack().to_dict(orient='index')
    stats['attribute_share'] = attr
    with open(osp.join(out, 'eda_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    edges = [0, 8, 12, 16, 24, 32, 64, 128, 1e9]
    labs = ['<8', '8–12', '12–16', '16–24', '24–32', '32–64', '64–128', '≥128']
    x = np.arange(len(labs))
    for k, (s, c) in enumerate((('train', S.BLUE), ('val', S.ORANGE))):
        cnt = pd.cut(valid[valid.split == s]['size'], edges, right=False,
                     labels=labs).value_counts(normalize=True).reindex(labs)
        axes[0].bar(x + (k - .5) * .4, cnt, .4, color=c, label=s)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labs, rotation=30)
    axes[0].set(xlabel='Kích thước mặt √(w·h) trên ảnh gốc (px)',
                ylabel='Tỷ lệ khuôn mặt')
    axes[0].set_title('Phân bố kích thước khuôn mặt', loc='left')
    axes[0].legend(frameon=False)
    edges2 = [0, 1, 2, 3, 6, 11, 51, 1e9]
    labs2 = ['0', '1', '2', '3–5', '6–10', '11–50', '>50']
    for k, (s, n, c) in enumerate((('train', ntr, S.BLUE),
                                   ('val', nva, S.ORANGE))):
        cnt = pd.cut(pd.Series(n), edges2, right=False, labels=labs2) \
            .value_counts(normalize=True).reindex(labs2)
        axes[1].bar(np.arange(len(labs2)) + (k - .5) * .4, cnt, .4, color=c,
                    label=s)
    axes[1].set_xticks(np.arange(len(labs2)))
    axes[1].set_xticklabels(labs2)
    axes[1].set(xlabel='Số khuôn mặt trên một ảnh', ylabel='Tỷ lệ ảnh')
    axes[1].set_title('Số khuôn mặt trên mỗi ảnh', loc='left')
    axes[1].legend(frameon=False)
    S.save(fig, osp.join(out, 'eda_sizes.png'))

    try:
        augmentation_figure(osp.join(out, 'augmentation.png'))
    except Exception as e:  # the figure is optional
        print('augmentation figure skipped:', e)


if __name__ == '__main__':
    main()
