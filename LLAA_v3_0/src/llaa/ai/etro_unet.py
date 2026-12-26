"""ETRO Lnd-Sgm VGG16-U-Net architecture adapter.

Adapted from ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm (Apache-2.0)
and its credited Ternaus decoder blocks (MIT). Changes: no pretrained
network download; weights must be supplied locally and loaded separately.
Upstream revisions and licenses are recorded in third_party/licenses/.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import vgg16


def _conv3x3(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)


class _ConvRelu(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = _conv3x3(in_channels, out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, middle_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.block = nn.Sequential(
            _ConvRelu(in_channels, middle_channels),
            nn.ConvTranspose2d(middle_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ETROUNet(nn.Module):
    """VGG16 encoder + U-Net decoder used by the ETRO segmentation checkpoints."""

    def __init__(self, number_landmarks: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        relu = nn.ReLU(inplace=True)
        encoder = vgg16(weights=None).features

        self.conv1 = nn.Sequential(encoder[0], relu, encoder[2], relu)
        self.conv2 = nn.Sequential(encoder[5], relu, encoder[7], relu)
        self.conv3 = nn.Sequential(encoder[10], relu, encoder[12], relu, encoder[14], relu)
        self.conv4 = nn.Sequential(encoder[17], relu, encoder[19], relu, encoder[21], relu)
        self.conv5 = nn.Sequential(encoder[24], relu, encoder[26], relu, encoder[28], relu)

        filters = 32
        self.center = _DecoderBlock(512, filters * 8 * 2, filters * 8)
        self.dec5 = _DecoderBlock(512 + filters * 8, filters * 8 * 2, filters * 8)
        self.dec4 = _DecoderBlock(512 + filters * 8, filters * 8 * 2, filters * 8)
        self.dec3 = _DecoderBlock(256 + filters * 8, filters * 4 * 2, filters * 2)
        self.dec2 = _DecoderBlock(128 + filters * 2, filters * 2 * 2, filters)
        self.dec1 = _ConvRelu(64 + filters, filters)
        self.final = nn.Conv2d(filters, number_landmarks, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1 = self.conv1(x)
        conv2 = self.conv2(self.pool(conv1))
        conv3 = self.conv3(self.pool(conv2))
        conv4 = self.conv4(self.pool(conv3))
        conv5 = self.conv5(self.pool(conv4))
        center = self.center(self.pool(conv5))
        dec5 = self.dec5(torch.cat([center, conv5], dim=1))
        dec4 = self.dec4(torch.cat([dec5, conv4], dim=1))
        dec3 = self.dec3(torch.cat([dec4, conv3], dim=1))
        dec2 = self.dec2(torch.cat([dec3, conv2], dim=1))
        dec1 = self.dec1(torch.cat([dec2, conv1], dim=1))
        return self.final(dec1)
