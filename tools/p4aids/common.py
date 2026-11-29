"""Shared helpers for the P4AIDS analysis scripts.

Everything here works on a trained SCRFD checkpoint and the WIDERFace
validation split. Nothing here trains or changes the model.
"""
import os
import os.path as osp
import sys

import numpy as np
import torch

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mmcv  # noqa: E402
from mmcv.ops import nms  # noqa: E402
from mmcv.parallel import collate, scatter  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402

from mmdet.core import distance2bbox  # noqa: E402
from mmdet.datasets.pipelines import Compose  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

from wider_io import *  # noqa: E402,F401,F403  paths and NumPy helpers


def load_model(config, checkpoint, device='cuda:0', scale=640):
    """Build the detector, load weights and set the test resolution.

    ``scale`` follows ``tools/test_widerface.py``: the image is resized so
    that it fits in ``scale x scale`` (aspect ratio kept) and padded.
    """
    cfg = mmcv.Config.fromfile(config)
    cfg.model.pretrained = None
    for p in cfg.data.test.pipeline:
        if p.type == 'MultiScaleFlipAug':
            p.img_scale = (scale, scale)
            for t in p.transforms:
                if t.type == 'Pad':
                    t.size = (scale, scale)
    cfg.data.test.pipeline[0].type = 'LoadImageFromWebcam'
    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
    load_checkpoint(model, checkpoint, map_location='cpu', logger='silent')
    model.cfg = cfg
    model.to(device).eval()
    model.pipeline = Compose(cfg.data.test.pipeline)
    return model


def prepare(model, img_bgr):
    """Run the model's own test pipeline. Returns (img tensor, img_meta)."""
    data = model.pipeline(dict(img=img_bgr))
    data = collate([data], samples_per_gpu=1)
    device = next(model.parameters()).device
    data = scatter(data, [device])[0]
    return data['img'][0], data['img_metas'][0][0]


def raw_outputs(model, img):
    """Backbone+neck features and per-level head outputs."""
    feats = model.extract_feat(img)
    cls_scores, bbox_preds, _ = model.bbox_head(feats)
    return feats, cls_scores, bbox_preds


def decode(model, cls_scores, bbox_preds, img_meta, score_thr=0.02,
           nms_iou=0.45, rescale=True):
    """Decode head outputs like SCRFDHead.get_bboxes, but keep provenance.

    Returns a dict of numpy arrays: ``boxes`` (N, 4) x1y1x2y2, ``scores``
    (N,), ``level`` (N,) FPN level index, ``index`` (N,) flat anchor index
    inside that level (needed to explain one detection).
    """
    head = model.bbox_head
    strides = [s[0] for s in head.anchor_generator.strides]
    sizes = [c.shape[-2:] for c in cls_scores]
    anchors = head.anchor_generator.grid_anchors(sizes,
                                                 device=cls_scores[0].device)
    all_b, all_s, all_l, all_i = [], [], [], []
    for lvl, (cs, bp, stride, anc) in enumerate(
            zip(cls_scores, bbox_preds, strides, anchors)):
        s = cs[0].permute(1, 2, 0).reshape(-1).sigmoid()
        bp = bp[0].permute(1, 2, 0)
        if head.use_dfl:
            bp = head.integral(bp) * stride
        else:
            bp = bp.reshape(-1, 4) * stride
        boxes = distance2bbox(head.anchor_center(anc), bp,
                              max_shape=img_meta['img_shape'])
        keep = s > score_thr
        idx = torch.nonzero(keep).squeeze(1)
        all_b.append(boxes[keep])
        all_s.append(s[keep])
        all_l.append(torch.full_like(idx, lvl))
        all_i.append(idx)
    boxes = torch.cat(all_b)
    scores = torch.cat(all_s)
    level = torch.cat(all_l)
    index = torch.cat(all_i)
    if rescale:
        boxes = boxes / boxes.new_tensor(img_meta['scale_factor'])
    if len(scores):
        _, keep = nms(boxes.float().contiguous(), scores.float().contiguous(),
                      nms_iou)
        boxes, scores, level, index = (boxes[keep], scores[keep], level[keep],
                                       index[keep])
    return dict(boxes=boxes.detach().cpu().numpy(),
                scores=scores.detach().cpu().numpy(),
                level=level.cpu().numpy(), index=index.cpu().numpy())


@torch.no_grad()
def detect(model, img_bgr, score_thr=0.02, nms_iou=0.45):
    img, meta = prepare(model, img_bgr)
    _, cls_scores, bbox_preds = raw_outputs(model, img)
    return decode(model, cls_scores, bbox_preds, meta, score_thr, nms_iou)
