# SCRFD-10G with Squeeze-and-Excitation (SE) Backbone
# Paper: https://arxiv.org/abs/1709.01507
# Change: Replace ResNetV1e → ResNetV1eSE (adds SE blocks to every BasicBlock)
# SE adds channel attention: GAP → FC → ReLU → FC → Sigmoid → scale
# Extra params: ~0.02M (+0.5%), Extra FLOPs: negligible
_base_ = './scrfd_10g_baseline.py'

# Override backbone only: ResNetV1e → ResNetV1eSE
model = dict(
    backbone=dict(
        type='ResNetV1eSE',
        se_reduction=16,
        depth=0,
        block_cfg=dict(
            block='BasicBlock',
            stage_blocks=(3, 4, 2, 3),
            stage_planes=[56, 88, 88, 224]),
        base_channels=56,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch'))

total_epochs = 80
