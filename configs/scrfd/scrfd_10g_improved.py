# SCRFD-10G Improved: Combined best improvements
# Combines: Cosine LR + Batch 32 + Multi-scale crop
# Note: GIoU removed - incompatible with SCRFD integral regression (causes NaN)
# Expected: +1.0-1.5 mAP vs baseline
_base_ = './scrfd_10g_baseline.py'

# === 1. Cosine LR ===
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=0.001,
    min_lr_ratio=1e-5)

# === 2. Batch 32 + Scaled LR ===
optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0005)

# === 3. Multi-scale via wider crop range ===
train_pipeline = [
    dict(type='LoadImageFromFile', to_float32=True),
    dict(type='LoadAnnotations', with_bbox=True, with_keypoints=True),
    dict(
        type='RandomSquareCrop',
        crop_choice=[0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0],
        bbox_clip_border=False),
    dict(
        type='Resize',
        img_scale=(640, 640),
        keep_ratio=False,
        bbox_clip_border=False),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18),
    dict(
        type='Normalize',
        mean=[127.5, 127.5, 127.5],
        std=[128.0, 128.0, 128.0],
        to_rgb=True),
    dict(type='DefaultFormatBundle'),
    dict(
        type='Collect',
        keys=[
            'img', 'gt_bboxes', 'gt_labels', 'gt_bboxes_ignore',
            'gt_keypointss'
        ])
]

data = dict(
    samples_per_gpu=32,
    workers_per_gpu=4,
    train=dict(pipeline=train_pipeline))

total_epochs = 80
checkpoint_config = dict(interval=10)
evaluation = dict(interval=10, metric='mAP')
