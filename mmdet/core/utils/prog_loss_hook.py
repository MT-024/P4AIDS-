"""ProgLoss Hook: Updates the SCRFDHead with current epoch info for
Progressive Loss Balancing.
"""
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class ProgLossHook(Hook):
    """Hook to update SCRFDHead with current epoch/total_epochs for ProgLoss.

    This hook runs at the beginning of each epoch to provide the head
    with the training progress, enabling progressive loss weight adjustment.
    """

    def before_run(self, runner):
        """Set total_epochs at the start of training."""
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module
        head = model.bbox_head
        if hasattr(head, 'total_epochs'):
            head.total_epochs = runner.max_epochs

    def before_train_epoch(self, runner):
        """Update current_epoch at the start of each epoch."""
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module
        head = model.bbox_head
        if hasattr(head, 'current_epoch'):
            head.current_epoch = runner.epoch
