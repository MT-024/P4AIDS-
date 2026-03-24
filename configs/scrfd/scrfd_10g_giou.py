# SCRFD-10G with GIoU Loss (replacing DIoU)
# ⚠️  WARNING: GIoU loss is INCOMPATIBLE with SCRFD's integral regression
#    (reg_max=8). Causes NaN loss from epoch 1. DO NOT USE.
#    Use CIoU or keep DIoU instead.
_base_ = './scrfd_10g_baseline.py'

# NOT RECOMMENDED - causes NaN
# model = dict(
#     bbox_head=dict(
#         loss_bbox=dict(type='GIoULoss', loss_weight=2.0)))

total_epochs = 80
