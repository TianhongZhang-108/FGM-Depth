import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import BasicBlock, Bottleneck


def _disable_inplace_relu(m):
    for name, child in m.named_children():
        if isinstance(child, nn.ReLU):
            setattr(m, name, nn.ReLU(inplace=False))
        else:
            _disable_inplace_relu(child)


class _SafeBasicBlock(BasicBlock):
    # Retained from the supplied experiment implementation for behavioral
    # compatibility. Its ReLU placement differs from torchvision's canonical
    # BasicBlock (activation is applied before residual addition); see
    # docs/IMPLEMENTATION_NOTES.md before changing this forward path.
    def forward(self, x):
        identity = x
        out = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _SafeBottleneck(Bottleneck):
    def forward(self, x):
        identity = x
        out = self.bn3(self.conv3(self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


def _fix_resnet_inplace(m):
    for _, child in m.named_children():
        if isinstance(child, Bottleneck):
            child.__class__ = _SafeBottleneck
        elif isinstance(child, BasicBlock):
            child.__class__ = _SafeBasicBlock
        else:
            _fix_resnet_inplace(child)


def build_resnet_encoder(name: str, pretrained: bool = True):
    """
    Returns (encoder_stages, enc_channels) where encoder_stages is an
    nn.ModuleList of 5 sequential stages exposing a uniform .encoder interface.
    enc_channels: list of output channels for [stage1..stage5].
    """
    if name == 'resnet18':
        try:
            from torchvision.models import ResNet18_Weights
            r = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception:
            r = models.resnet18(pretrained=pretrained)
        channels = [64, 64, 128, 256, 512]
    elif name == 'resnet50':
        try:
            from torchvision.models import ResNet50_Weights
            r = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception:
            r = models.resnet50(pretrained=pretrained)
        channels = [64, 256, 512, 1024, 2048]
    else:
        raise ValueError(f"Unsupported encoder: {name}")

    _disable_inplace_relu(r)
    _fix_resnet_inplace(r)

    stages = nn.ModuleList([
        nn.Sequential(r.conv1, r.bn1, r.relu),   # stride 2  → 1/2
        nn.Sequential(r.maxpool, r.layer1),        # stride 2  → 1/4
        r.layer2,                                  # stride 2  → 1/8
        r.layer3,                                  # stride 2  → 1/16
        r.layer4,                                  # stride 2  → 1/32
    ])
    return stages, channels
