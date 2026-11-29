# SCRFD-10G with Cosine Annealing LR
# Improvement: Smooth LR decay instead of step drops
# Expected: +0.3-0.5 mAP vs baseline
_base_ = './scrfd_10g_baseline.py'

# Override LR schedule: Cosine Annealing
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=0.001,
    min_lr_ratio=1e-5)

total_epochs = 80
