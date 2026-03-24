# SCRFD-10G with Batch 32 + Scaled LR
# Improvement: Larger batch (32GB VRAM), linear LR scaling
# Expected: ~30% faster training, more stable gradients
_base_ = './scrfd_10g_baseline.py'

# Scale LR linearly: lr = 0.01 * (32/16) = 0.02
optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0005)

# Larger batch size
data = dict(
    samples_per_gpu=32,
    workers_per_gpu=4)

total_epochs = 80
