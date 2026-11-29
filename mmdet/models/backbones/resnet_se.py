"""ResNet backbone with Squeeze-and-Excitation (SE) blocks.

Reference: Hu et al., "Squeeze-and-Excitation Networks" (https://arxiv.org/abs/1709.01507)

This module defines:
  - SEBlock: channel attention module
  - SEBasicBlock: BasicBlock + SE
  - ResNetV1eSE: ResNetV1e using SEBasicBlock
"""
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import build_conv_layer, build_norm_layer, kaiming_init, constant_init
from mmcv.runner import load_checkpoint
from torch.nn.modules.batchnorm import _BatchNorm

from mmdet.utils import get_root_logger
from ..builder import BACKBONES
from ..utils import ResLayer
from .resnet import ResNet, BasicBlock


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block.

    Applies channel-wise attention by:
      1. Squeeze: Global Average Pooling → (B, C, 1, 1)
      2. Excitation: FC → ReLU → FC → Sigmoid → (B, C, 1, 1)
      3. Scale: element-wise multiply with input features

    Args:
        channels (int): Number of input channels.
        reduction (int): Channel reduction ratio for the bottleneck. Default: 16.
    """

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        mid_channels = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SEBasicBlock(nn.Module):
    """BasicBlock with SE attention after the second convolution.

    Structure: conv1 → bn1 → relu → conv2 → bn2 → SE → residual add → relu
    """
    expansion = 1

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 se_reduction=16):
        super(SEBasicBlock, self).__init__()
        assert dcn is None, 'Not implemented yet.'
        assert plugins is None, 'Not implemented yet.'

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)

        self.conv1 = build_conv_layer(
            conv_cfg, inplanes, planes, 3,
            stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.add_module(self.norm1_name, norm1)
        self.conv2 = build_conv_layer(
            conv_cfg, planes, planes, 3, padding=1, bias=False)
        self.add_module(self.norm2_name, norm2)

        # SE block after conv2+bn2
        self.se = SEBlock(planes, reduction=se_reduction)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.with_cp = with_cp

    @property
    def norm1(self):
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        return getattr(self, self.norm2_name)

    def forward(self, x):

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.norm2(out)

            # SE attention
            out = self.se(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity
            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)
        return out


@BACKBONES.register_module()
class ResNetV1eSE(ResNet):
    """ResNetV1e with Squeeze-and-Excitation blocks in every BasicBlock.

    Inherits from ResNet (same as ResNetV1e) but replaces BasicBlock with
    SEBasicBlock. No changes to existing ResNet/ResNetV1e code.

    Extra Args:
        se_reduction (int): SE bottleneck reduction ratio. Default: 16.
    """

    def __init__(self, se_reduction=16, **kwargs):
        self.se_reduction = se_reduction
        super(ResNetV1eSE, self).__init__(
            deep_stem=True, avg_down=True, no_pool33=True, **kwargs)

    def make_res_layer(self, **kwargs):
        """Override to use SEBasicBlock instead of BasicBlock."""
        block = kwargs.pop('block')
        if block == BasicBlock:
            kwargs['block'] = SEBasicBlock
        else:
            kwargs['block'] = block
        return ResLayer(**kwargs)

    def init_weights(self, pretrained=None):
        """Initialize weights, including SE FC layers."""
        if isinstance(pretrained, str):
            logger = get_root_logger()
            load_checkpoint(self, pretrained, strict=False, logger=logger)
        elif pretrained is None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    kaiming_init(m)
                elif isinstance(m, (_BatchNorm, nn.GroupNorm)):
                    constant_init(m, 1)
                elif isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

            if self.zero_init_residual:
                for m in self.modules():
                    if isinstance(m, SEBasicBlock):
                        constant_init(m.norm2, 0)
        else:
            raise TypeError('pretrained must be a str or None')
