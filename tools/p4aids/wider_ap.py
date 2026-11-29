"""Fast WIDERFace Easy/Medium/Hard AP with the same rules as
``mmdet.core.evaluation.widerface.wider_evaluation``.

The official code computes overlaps through a multiprocessing pool, one call
per detection; on Windows this takes tens of minutes per checkpoint. Here the
overlaps and the precision-recall bookkeeping are vectorised, while the
matching rules, the score normalisation, the 1000 thresholds and the AP
formula are kept. ``check_against_official`` compares both on real images.
"""
import copy
import itertools

import numpy as np

from mmdet.core.evaluation.widerface import (dataset_pr_info, get_gt_boxes,
                                             image_eval, img_pr_info,
                                             norm_score, voc_ap)

THRESH_NUM = 1000


def overlaps_plus1(pred, gt):
    """IoU with the +1 pixel convention of the official code. Boxes x1y1x2y2."""
    x1 = np.maximum(pred[:, None, 0], gt[None, :, 0])
    y1 = np.maximum(pred[:, None, 1], gt[None, :, 1])
    x2 = np.minimum(pred[:, None, 2], gt[None, :, 2])
    y2 = np.minimum(pred[:, None, 3], gt[None, :, 3])
    w, h = x2 - x1 + 1, y2 - y1 + 1
    inter = w * h
    pa = (pred[:, 2] - pred[:, 0] + 1) * (pred[:, 3] - pred[:, 1] + 1)
    ga = (gt[:, 2] - gt[:, 0] + 1) * (gt[:, 3] - gt[:, 1] + 1)
    o = inter / (pa[:, None] + ga[None, :] - inter)
    o[(w <= 0) | (h <= 0)] = 0
    return o


def fast_image_eval(pred, gt, keep, iou_thresh):
    """Same outputs as the official ``image_eval``. pred/gt are xywh."""
    p = pred[:, :4].copy()
    g = gt.copy()
    p[:, 2:] += p[:, :2]
    g[:, 2:] += g[:, :2]
    ov = overlaps_plus1(p, g)
    max_ov = ov.max(axis=1)
    max_idx = ov.argmax(axis=1)
    hit = max_ov >= iou_thresh
    kept = keep[max_idx] == 1
    # A detection on an ignored face is dropped from the proposals.
    proposal_list = np.where(hit & ~kept, -1.0, 1.0)
    # A kept face counts as recalled from the first detection that hits it.
    first = np.zeros(len(p))
    good = np.nonzero(hit & kept)[0]
    if len(good):
        _, pos = np.unique(max_idx[good], return_index=True)
        first[good[pos]] = 1
    pred_recall = np.cumsum(first)
    return pred_recall, proposal_list


def fast_img_pr_info(pred, proposal_list, pred_recall):
    """Same as the official ``img_pr_info`` (first output only)."""
    ths = 1 - (np.arange(THRESH_NUM) + 1) / THRESH_NUM
    s = pred[:, 4]
    if np.all(s[1:] <= s[:-1]):
        # sorted by score: the last index above a threshold is a count
        n_above = np.searchsorted(-s, -ths, side='right')
        has = n_above > 0
        last = n_above - 1
    else:
        ok = s[:, None] >= ths[None, :]
        has = ok.any(axis=0)
        last = len(pred) - 1 - np.argmax(ok[::-1], axis=0)
    cum_prop = np.cumsum(proposal_list == 1)
    pr = np.zeros((THRESH_NUM, 2))
    pr[has, 0] = cum_prop[last[has]]
    pr[has, 1] = pred_recall[last[has]]
    return pr


def _iter_images(gt_path):
    facebox_list, event_list, file_list, hard, medium, easy = get_gt_boxes(
        gt_path)
    return facebox_list, event_list, file_list, [easy, medium, hard]


def wider_ap(pred, gt_path, iou_thresh=0.5, return_curves=False):
    """AP for easy/medium/hard. ``pred[event][image] = (N, 5) xywh+score``."""
    pred = norm_score(copy.deepcopy(pred))
    facebox_list, event_list, file_list, settings = _iter_images(gt_path)
    aps, curves = [], []
    for gt_list in settings:
        count_face = 0
        pr_curve = np.zeros((THRESH_NUM, 2))
        for i in range(len(event_list)):
            event = str(event_list[i][0][0])
            img_list = file_list[i][0]
            for j in range(len(img_list)):
                name = str(img_list[j][0][0])
                pred_info = pred[event][name]
                gt_boxes = facebox_list[i][0][j][0].astype('float')
                keep_index = gt_list[i][0][j][0]
                count_face += len(keep_index)
                if len(gt_boxes) == 0 or len(pred_info) == 0:
                    continue
                keep = np.zeros(gt_boxes.shape[0], dtype=np.int64)
                if len(keep_index):
                    keep[keep_index - 1] = 1
                pred_recall, proposal = fast_image_eval(pred_info, gt_boxes,
                                                        keep, iou_thresh)
                pr_curve += fast_img_pr_info(pred_info, proposal, pred_recall)
        with np.errstate(invalid='ignore', divide='ignore'):
            curve = dataset_pr_info(THRESH_NUM, pr_curve, count_face)
        aps.append(float(voc_ap(curve[:, 1], curve[:, 0])))
        curves.append(curve)
    return (aps, curves) if return_curves else aps


class _SerialPool:
    starmap = staticmethod(lambda f, it: list(itertools.starmap(f, it)))


def check_against_official(pred, gt_path, n_images=300, iou_thresh=0.5):
    """Max absolute difference between the fast and the official per-image
    precision-recall counts on the first ``n_images`` images of each setting.
    """
    pred = norm_score(copy.deepcopy(pred))
    facebox_list, event_list, file_list, settings = _iter_images(gt_path)
    worst, seen = 0.0, 0
    for gt_list in settings:
        k = 0
        for i in range(len(event_list)):
            event = str(event_list[i][0][0])
            img_list = file_list[i][0]
            for j in range(len(img_list)):
                if k >= n_images:
                    break
                pred_info = pred[event][str(img_list[j][0][0])]
                gt_boxes = facebox_list[i][0][j][0].astype('float')
                keep_index = gt_list[i][0][j][0]
                if len(gt_boxes) == 0 or len(pred_info) == 0:
                    continue
                keep = np.zeros(gt_boxes.shape[0], dtype=np.int64)
                if len(keep_index):
                    keep[keep_index - 1] = 1
                r1, p1 = image_eval(pred_info, gt_boxes, keep, iou_thresh,
                                    _SerialPool)
                a = img_pr_info(THRESH_NUM, pred_info, p1, r1)[0]
                r2, p2 = fast_image_eval(pred_info, gt_boxes, keep, iou_thresh)
                b = fast_img_pr_info(pred_info, p2, r2)
                worst = max(worst, float(np.abs(a - b).max()))
                k += 1
                seen += 1
    return worst, seen
