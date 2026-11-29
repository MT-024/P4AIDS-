"""Parameters, FLOPs and GPU latency of the three SCRFD variants.

Cost does not depend on the trained weights, so all three configs can be
measured even where no checkpoint is available. Example:
    python tools/p4aids/benchmark.py
"""
import json
import os.path as osp
import time

import mmcv
import numpy as np
import torch
from mmcv.cnn import get_model_complexity_info

import common as C
from mmdet.models import build_detector

VARIANTS = {
    'baseline': 'configs/scrfd/scrfd_10g_baseline.py',
    'scrfd_se': 'configs/scrfd/scrfd_10g_se.py',
    'scrfd_v26': 'configs/scrfd/scrfd_v26.py',
}


def build(cfg_path):
    cfg = mmcv.Config.fromfile(osp.join(C.ROOT, cfg_path))
    cfg.model.pretrained = None
    return build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)


@torch.no_grad()
def latency(model, size, batch=1, warmup=20, iters=100):
    x = torch.randn(batch, 3, size, size, device='cuda')
    for _ in range(warmup):
        model.bbox_head(model.extract_feat(x))
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.bbox_head(model.extract_feat(x))
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def main():
    out = C.ensure_dir(osp.join(C.RESULTS, 'benchmark'))
    torch.backends.cudnn.benchmark = True
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               variants={})
    for name, cfg in VARIANTS.items():
        m = build(cfg)
        m.eval()
        m.forward = m.forward_dummy
        flops, params = get_model_complexity_info(
            m, (3, 640, 640), print_per_layer_stat=False, as_strings=False)
        m = build(cfg).cuda().eval()
        row = dict(config=cfg, gflops_640=flops / 1e9, params_m=params / 1e6)
        for size in (640, 960):
            row[f'ms_{size}'] = latency(m, size)
        row['fps_640'] = 1000 / row['ms_640']
        res['variants'][name] = row
        print(name, json.dumps(row, indent=1))
        del m
        torch.cuda.empty_cache()
    with open(osp.join(out, 'benchmark.json'), 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()
