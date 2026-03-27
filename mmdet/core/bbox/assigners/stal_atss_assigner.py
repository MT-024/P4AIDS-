"""STAL-ATSS Assigner: Small-Target-Aware Label Assignment + ATSS.

Extends ATSSAssigner with a minimum positive anchor guarantee for small targets,
inspired by YOLOv26's STAL (Small-Target-Aware Label Assignment).
"""
import torch

from ..builder import BBOX_ASSIGNERS
from ..iou_calculators import build_iou_calculator
from .assign_result import AssignResult
from .base_assigner import BaseAssigner


@BBOX_ASSIGNERS.register_module()
class StalATSSAssigner(BaseAssigner):
    """ATSS Assigner with Small-Target-Aware Label Assignment (STAL).

    Extends ATSSAssigner to guarantee a minimum number of positive anchors
    for small ground truth targets, improving small face detection recall.

    Args:
        topk (int): Number of bbox selected in each level for ATSS.
        small_threshold (float): Area threshold (in pixels²) below which a GT
            is considered "small". Default: 256 (≈16×16).
        min_pos (int): Minimum number of positive anchors guaranteed for
            small targets. Default: 3.
        mode (int): Distance mode for center-in-gt check. Default: 0.
        iou_calculator (dict): IoU calculator config.
        ignore_iof_thr (float): IoF threshold for ignoring. Default: -1.
    """

    def __init__(self,
                 topk,
                 small_threshold=256.0,
                 min_pos=3,
                 mode=0,
                 iou_calculator=dict(type='BboxOverlaps2D'),
                 ignore_iof_thr=-1):
        self.topk = topk
        self.small_threshold = small_threshold
        self.min_pos = min_pos
        self.mode = mode
        self.iou_calculator = build_iou_calculator(iou_calculator)
        self.ignore_iof_thr = ignore_iof_thr

    def assign(self,
               bboxes,
               num_level_bboxes,
               gt_bboxes,
               gt_bboxes_ignore=None,
               gt_labels=None):
        """Assign gt to bboxes with STAL enhancement for small targets.

        Same as ATSSAssigner but with an extra step:
        After standard ATSS assignment, for each small GT (area < threshold),
        if the number of assigned positives < min_pos, force-assign the
        nearest (by center distance) anchors as positives.
        """
        INF = 100000000
        bboxes = bboxes[:, :4]
        num_gt, num_bboxes = gt_bboxes.size(0), bboxes.size(0)

        # compute iou between all bbox and gt
        overlaps = self.iou_calculator(bboxes, gt_bboxes)

        # assign 0 by default
        assigned_gt_inds = overlaps.new_full((num_bboxes, ),
                                             0,
                                             dtype=torch.long)

        if num_gt == 0 or num_bboxes == 0:
            max_overlaps = overlaps.new_zeros((num_bboxes, ))
            if num_gt == 0:
                assigned_gt_inds[:] = 0
            if gt_labels is None:
                assigned_labels = None
            else:
                assigned_labels = overlaps.new_full((num_bboxes, ),
                                                    -1,
                                                    dtype=torch.long)
            return AssignResult(
                num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels)

        # compute center distance between all bbox and gt
        gt_cx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2.0
        gt_cy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2.0
        gt_points = torch.stack((gt_cx, gt_cy), dim=1)

        gt_width = gt_bboxes[:, 2] - gt_bboxes[:, 0]
        gt_height = gt_bboxes[:, 3] - gt_bboxes[:, 1]
        gt_area_raw = gt_width * gt_height
        gt_area = torch.sqrt(torch.clamp(gt_area_raw, min=1e-4))

        bboxes_cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
        bboxes_cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
        bboxes_points = torch.stack((bboxes_cx, bboxes_cy), dim=1)

        distances = (bboxes_points[:, None, :] -
                     gt_points[None, :, :]).pow(2).sum(-1).sqrt()

        if (self.ignore_iof_thr > 0 and gt_bboxes_ignore is not None
                and gt_bboxes_ignore.numel() > 0 and bboxes.numel() > 0):
            ignore_overlaps = self.iou_calculator(
                bboxes, gt_bboxes_ignore, mode='iof')
            ignore_max_overlaps, _ = ignore_overlaps.max(dim=1)
            ignore_idxs = ignore_max_overlaps > self.ignore_iof_thr
            distances[ignore_idxs, :] = INF
            assigned_gt_inds[ignore_idxs] = -1

        # ===== Standard ATSS: Select topk candidates per level =====
        candidate_idxs = []
        start_idx = 0
        for level, bboxes_per_level in enumerate(num_level_bboxes):
            bboxes_per_level = int(bboxes_per_level)
            end_idx = start_idx + bboxes_per_level
            distances_per_level = distances[start_idx:end_idx, :]
            selectable_k = min(self.topk, bboxes_per_level)
            _, topk_idxs_per_level = distances_per_level.topk(
                selectable_k, dim=0, largest=False)
            candidate_idxs.append(topk_idxs_per_level + start_idx)
            start_idx = end_idx
        candidate_idxs = torch.cat(candidate_idxs, dim=0)

        # compute IoU threshold per gt: mean + std
        candidate_overlaps = overlaps[candidate_idxs, torch.arange(num_gt)]
        overlaps_mean_per_gt = candidate_overlaps.mean(0)
        overlaps_std_per_gt = candidate_overlaps.std(0)
        overlaps_thr_per_gt = overlaps_mean_per_gt + overlaps_std_per_gt

        is_pos = candidate_overlaps >= overlaps_thr_per_gt[None, :]

        # limit the positive sample's center in gt
        for gt_idx in range(num_gt):
            candidate_idxs[:, gt_idx] += gt_idx * num_bboxes
        ep_bboxes_cx = bboxes_cx.view(1, -1).expand(
            num_gt, num_bboxes).contiguous().view(-1)
        ep_bboxes_cy = bboxes_cy.view(1, -1).expand(
            num_gt, num_bboxes).contiguous().view(-1)
        candidate_idxs = candidate_idxs.view(-1)

        l_ = ep_bboxes_cx[candidate_idxs].view(-1, num_gt) - gt_bboxes[:, 0]
        t_ = ep_bboxes_cy[candidate_idxs].view(-1, num_gt) - gt_bboxes[:, 1]
        r_ = gt_bboxes[:, 2] - ep_bboxes_cx[candidate_idxs].view(-1, num_gt)
        b_ = gt_bboxes[:, 3] - ep_bboxes_cy[candidate_idxs].view(-1, num_gt)
        dist_min = torch.stack([l_, t_, r_, b_], dim=1).min(dim=1)[0]
        dist_min.div_(gt_area)
        if self.mode == 0:
            is_in_gts = dist_min > 0.001
        elif self.mode == 1:
            is_in_gts = dist_min > -0.25
        elif self.mode == 2:
            is_in_gts = dist_min > -0.15
        else:
            is_in_gts = dist_min > 0.001
        is_pos = is_pos & is_in_gts

        # ===== STAL: Ensure min_pos anchors for small targets =====
        # Reshape is_pos to (num_candidates_per_gt, num_gt)
        num_candidates = is_pos.size(0)
        for gt_idx in range(num_gt):
            if gt_area_raw[gt_idx] < self.small_threshold:
                pos_count = is_pos[:, gt_idx].sum().item()
                if pos_count < self.min_pos:
                    # Get distances for this gt's candidates (before offset)
                    # candidate_idxs is already flattened with offsets;
                    # use the original distances to find nearest anchors
                    gt_distances = distances[:, gt_idx]  # (num_bboxes,)
                    _, nearest_idxs = gt_distances.topk(
                        self.min_pos, largest=False)
                    # Map nearest_idxs into the candidate index space
                    # by directly forcing assignment later
                    # For now, we record them for forced assignment
                    # We'll handle this after the overlap_inf step
                    pass  # Handled below in forced assignment

        # if an anchor box is assigned to multiple gts,
        # the one with the highest IoU will be selected.
        overlaps_inf = torch.full_like(overlaps,
                                       -INF).t().contiguous().view(-1)
        index = candidate_idxs.view(-1)[is_pos.view(-1)]
        overlaps_inf[index] = overlaps.t().contiguous().view(-1)[index]
        overlaps_inf = overlaps_inf.view(num_gt, -1).t()

        max_overlaps, argmax_overlaps = overlaps_inf.max(dim=1)
        assigned_gt_inds[
            max_overlaps != -INF] = argmax_overlaps[max_overlaps != -INF] + 1

        # ===== STAL forced assignment for small targets =====
        for gt_idx in range(num_gt):
            if gt_area_raw[gt_idx] < self.small_threshold:
                current_pos = (assigned_gt_inds == (gt_idx + 1)).sum().item()
                if current_pos < self.min_pos:
                    # Find the nearest anchors by center distance
                    gt_distances = distances[:, gt_idx]
                    need = self.min_pos - current_pos
                    # Exclude already assigned to other GTs
                    sort_distances = gt_distances.clone()
                    already_assigned = assigned_gt_inds > 0
                    # Don't steal from other GTs that are also small
                    sort_distances[already_assigned] = INF
                    _, force_idxs = sort_distances.topk(
                        min(need, num_bboxes), largest=False)
                    for fi in force_idxs:
                        if sort_distances[fi] < INF:
                            assigned_gt_inds[fi] = gt_idx + 1
                            max_overlaps[fi] = overlaps[fi, gt_idx]

        if gt_labels is not None:
            assigned_labels = assigned_gt_inds.new_full((num_bboxes, ), -1)
            pos_inds = torch.nonzero(
                assigned_gt_inds > 0, as_tuple=False).squeeze()
            if pos_inds.numel() > 0:
                assigned_labels[pos_inds] = gt_labels[
                    assigned_gt_inds[pos_inds] - 1]
        else:
            assigned_labels = None
        return AssignResult(
            num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels)
