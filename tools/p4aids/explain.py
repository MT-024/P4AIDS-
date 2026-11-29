"""Explain SCRFD detections.

Three views:
1. Grad-CAM on each FPN output (stride 8/16/32) for the sum of confident face
   scores: shows which pyramid level reacts to which faces.
2. Grad-CAM for one detection plus occlusion sensitivity (grey patch slid
   over the face, score drop recorded): which pixels the score depends on.
3. Pointing game on random confident detections: share of detections whose
   Grad-CAM peak falls inside the detected box (sanity check of the maps).

Example:
    python tools/p4aids/explain.py configs/scrfd/scrfd_v26.py \
        work_dirs/scrfd_v26/epoch_80.pth --tag v26_e80
"""
import argparse
import json
import os.path as osp

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import style as S
from style import plt

STRIDES = [8, 16, 32]


def anchor_pos(cls_score, index):
    """Flat anchor index -> (anchor, y, x) on that level's map."""
    A, H, W = cls_score.shape[1:]
    y, rem = divmod(int(index), W * A)
    x, a = divmod(rem, A)
    return a, y, x


def cam_to_image(cam, meta):
    """Map a (h, w) map on the padded input back to the original image."""
    ph, pw = meta['pad_shape'][:2]
    h, w = meta['img_shape'][:2]
    oh, ow = meta['ori_shape'][:2]
    cam = F.interpolate(cam[None, None], size=(ph, pw), mode='bilinear',
                        align_corners=False)[0, 0, :h, :w]
    cam = cam.detach().cpu().numpy()
    return cv2.resize(cam, (ow, oh), interpolation=cv2.INTER_LINEAR)


def gradcam(model, img, target_fn):
    """Grad-CAM on every neck output for a scalar target."""
    model.zero_grad()
    with torch.enable_grad():
        feats = [f.detach().requires_grad_(True)
                 for f in model.extract_feat(img)]
        cls_scores, bbox_preds, _ = model.bbox_head(feats)
        target = target_fn(cls_scores)
        grads = torch.autograd.grad(target, feats, allow_unused=True)
    cams = []
    for f, g in zip(feats, grads):
        if g is None:
            cams.append(torch.zeros(f.shape[-2:], device=f.device))
            continue
        w = g.mean(dim=(2, 3), keepdim=True)
        cams.append(F.relu((w * f).sum(1))[0].detach())
    return cams, [c.detach() for c in cls_scores], bbox_preds


def overlay(ax, img_rgb, heat, title, boxes=None, color='lime'):
    ax.imshow(img_rgb)
    if heat is not None:
        hm = heat / (heat.max() + 1e-9)
        ax.imshow(hm, cmap='jet', alpha=0.45, vmin=0, vmax=1)
    for b in (boxes if boxes is not None else []):
        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                   fill=False, color=color, lw=1.2))
    ax.set_title(title, fontsize=11, loc='left')
    ax.axis('off')


def pick_examples(items):
    """Choose three val images deterministically from the annotations."""
    best = {}
    for name, xywh, attrs in items:
        valid = attrs[:, 3] == 0
        size = np.sqrt(xywh[:, 2] * xywh[:, 3])[valid]
        occ = attrs[valid, 4]
        n = len(size)
        if 20 <= n <= 120:
            k = (size < 20).sum()
            if k > best.get('crowd', (0, ''))[0]:
                best['crowd'] = (k, name)
        if 1 <= n <= 3 and size.min() > 150:
            k = size.min()
            if k > best.get('large', (0, ''))[0] and k < 400:
                best['large'] = (k, name)
        if 3 <= n <= 15:
            k = ((occ == 2) & (size > 40) & (size < 150)).sum()
            if k > best.get('occluded', (0, ''))[0]:
                best['occluded'] = (k, name)
    return {k: v[1] for k, v in best.items()}


@torch.no_grad()
def occlusion_map(model, img, level, a, y, x, box_in, meta, batch=32):
    """Score drop of one anchor when a grey patch covers each location.

    ``box_in`` is the detection box in input (resized) coordinates.
    """
    _, cls, _ = C.raw_outputs(model, img)
    s0 = cls[level][0, a, y, x].sigmoid().item()
    bw, bh = box_in[2] - box_in[0], box_in[3] - box_in[1]
    side = max(bw, bh)
    patch = int(max(4, round(side / 4)))
    step = max(2, patch // 2)
    h, w = meta['img_shape'][:2]
    x0, y0 = int(max(0, box_in[0] - side)), int(max(0, box_in[1] - side))
    x1, y1 = int(min(w, box_in[2] + side)), int(min(h, box_in[3] + side))
    coords = [(yy, xx) for yy in range(y0, max(y0 + 1, y1 - patch + 1), step)
              for xx in range(x0, max(x0 + 1, x1 - patch + 1), step)]
    heat = torch.zeros(img.shape[-2:], device=img.device)
    cnt = torch.zeros_like(heat)
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        imgs = img.repeat(len(chunk), 1, 1, 1)
        for j, (yy, xx) in enumerate(chunk):
            imgs[j, :, yy:yy + patch, xx:xx + patch] = 0  # 0 == grey after Normalize
        feats = model.extract_feat(imgs)
        cls_b, _, _ = model.bbox_head(feats)
        s = cls_b[level][:, a, y, x].sigmoid()
        for j, (yy, xx) in enumerate(chunk):
            heat[yy:yy + patch, xx:xx + patch] += (s0 - s[j]).clamp(min=0)
            cnt[yy:yy + patch, xx:xx + patch] += 1
    heat = heat / cnt.clamp(min=1)
    return heat, s0, (x0, y0, x1, y1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('checkpoint')
    p.add_argument('--tag', required=True)
    p.add_argument('--n-pointing', type=int, default=300)
    args = p.parse_args()
    out = C.ensure_dir(osp.join(C.RESULTS, 'explain'))
    model = C.load_model(args.config, args.checkpoint)
    items = C.read_wider_gt(C.VAL_GT_TXT)
    examples = pick_examples(items)
    print('examples:', examples)

    # ---- 1. per-level Grad-CAM for all confident faces ----
    fig, axes = plt.subplots(len(examples), 4, figsize=(15, 3.6 * len(examples)))
    for r, (kind, name) in enumerate(examples.items()):
        bgr = cv2.imread(osp.join(C.VAL_IMG_DIR, name))
        rgb = bgr[..., ::-1]
        img, meta = C.prepare(model, bgr)
        with torch.no_grad():
            _, cls0, bp0 = C.raw_outputs(model, img)
            det = C.decode(model, cls0, bp0, meta, 0.5)

        def target(cls_scores):
            t = 0
            for c in cls_scores:
                s = c.sigmoid()
                t = t + (s * (s > 0.5)).sum()
            return t

        cams, _, _ = gradcam(model, img, target)
        overlay(axes[r, 0], rgb, None, f'{kind}: {len(det["scores"])} mặt '
                f'(score ≥ 0,5)', det['boxes'])
        for li in range(3):
            overlay(axes[r, li + 1], rgb, cam_to_image(cams[li], meta),
                    f'Grad-CAM stride {STRIDES[li]}')
    fig.suptitle('Mỗi mức FPN phản ứng với một dải kích thước khuôn mặt',
                 x=0.01, ha='left', fontweight='bold')
    S.save(fig, osp.join(out, f'{args.tag}_gradcam_levels.png'))

    # ---- 2. one detection: Grad-CAM vs occlusion ----
    fig, axes = plt.subplots(len(examples), 3, figsize=(11, 3.6 * len(examples)))
    for r, (kind, name) in enumerate(examples.items()):
        bgr = cv2.imread(osp.join(C.VAL_IMG_DIR, name))
        rgb = bgr[..., ::-1]
        img, meta = C.prepare(model, bgr)
        with torch.no_grad():
            _, cls0, bp0 = C.raw_outputs(model, img)
            det_in = C.decode(model, cls0, bp0, meta, 0.3, rescale=False)
        sf = np.asarray(meta['scale_factor'])
        sizes = np.sqrt(np.prod(det_in['boxes'][:, 2:] - det_in['boxes'][:, :2],
                                axis=1))
        # the median-sized confident face is a typical example for that image
        k = int(np.argsort(sizes)[len(sizes) // 2])
        lvl, idx = int(det_in['level'][k]), int(det_in['index'][k])
        a, y, x = anchor_pos(cls0[lvl], idx)

        def target(cls_scores, lvl=lvl, a=a, y=y, x=x):
            return cls_scores[lvl][0, a, y, x]

        cams, _, _ = gradcam(model, img, target)
        box_o = det_in['boxes'][k] / sf
        heat, s0, reg = occlusion_map(model, img, lvl, a, y, x,
                                      det_in['boxes'][k], meta)
        heat_o = cam_to_image(heat, meta)
        x0, y0, x1, y1 = (np.array(reg) / sf).astype(int)
        crop = slice(y0, y1), slice(x0, x1)
        bx = box_o - np.array([x0, y0, x0, y0])
        cam_o = cam_to_image(cams[lvl], meta)
        overlay(axes[r, 0], rgb[crop], None,
                f'{kind}: score {s0:.2f}, stride {STRIDES[lvl]}', [bx])
        overlay(axes[r, 1], rgb[crop], cam_o[crop], 'Grad-CAM', [bx])
        overlay(axes[r, 2], rgb[crop], heat_o[crop], 'Occlusion: mức giảm score',
                [bx])
    S.save(fig, osp.join(out, f'{args.tag}_single_detection.png'))

    # ---- 3. pointing game ----
    rng = np.random.default_rng(0)
    order = rng.permutation(len(items))
    hits, total, by_level = 0, 0, {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    for ii in order:
        if total >= args.n_pointing:
            break
        name = items[ii][0]
        bgr = cv2.imread(osp.join(C.VAL_IMG_DIR, name))
        img, meta = C.prepare(model, bgr)
        with torch.no_grad():
            _, cls0, bp0 = C.raw_outputs(model, img)
            det_in = C.decode(model, cls0, bp0, meta, 0.5, rescale=False)
        if not len(det_in['scores']):
            continue
        k = int(rng.integers(len(det_in['scores'])))
        lvl, idx = int(det_in['level'][k]), int(det_in['index'][k])
        a, y, x = anchor_pos(cls0[lvl], idx)
        cams, _, _ = gradcam(model, img,
                             lambda c, lvl=lvl, a=a, y=y, x=x: c[lvl][0, a, y, x])
        cam = cams[lvl]
        ph, pw = meta['pad_shape'][:2]
        up = F.interpolate(cam[None, None], size=(ph, pw), mode='bilinear',
                           align_corners=False)[0, 0]
        py, px = np.unravel_index(int(up.argmax()), up.shape)
        b = det_in['boxes'][k]
        tol = STRIDES[lvl] / 2  # one feature cell of slack
        hit = (b[0] - tol <= px <= b[2] + tol) and (b[1] - tol <= py <= b[3] + tol)
        hits += hit
        total += 1
        by_level[lvl][0] += hit
        by_level[lvl][1] += 1
    res = dict(tag=args.tag, n=total, pointing_acc=hits / max(total, 1),
               by_stride={STRIDES[k]: dict(n=v[1], acc=v[0] / max(v[1], 1))
                          for k, v in by_level.items()},
               examples=examples)
    with open(osp.join(out, f'{args.tag}_pointing_game.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
