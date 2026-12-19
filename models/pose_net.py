import torch
import torch.nn as nn
from models.backbone import build_resnet_encoder


def _batch_rodrigues(aa):
    angle = torch.norm(aa, dim=1, keepdim=True) + 1e-8
    axis  = aa / angle
    cos, sin = torch.cos(angle), torch.sin(angle)
    rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
    B = aa.shape[0]
    K = torch.zeros(B, 3, 3, device=aa.device)
    K[:, 0, 1] = -rz;  K[:, 0, 2] =  ry
    K[:, 1, 0] =  rz;  K[:, 1, 2] = -rx
    K[:, 2, 0] = -ry;  K[:, 2, 1] =  rx
    eye = torch.eye(3, device=aa.device).unsqueeze(0)
    return eye + sin.unsqueeze(-1) * K + (1 - cos).unsqueeze(-1) * torch.bmm(K, K)


class PoseNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        stages, _ = build_resnet_encoder('resnet18', pretrained)
        # Replace first conv to accept 6-channel input (ref + src)
        orig = list(stages[0].children())
        new_conv = nn.Conv2d(6, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            w = orig[0].weight.data
            new_conv.weight.data[:, :3] = w
            new_conv.weight.data[:, 3:] = w
        self.encoder = nn.Sequential(new_conv, orig[1], orig[2])  # conv+bn+relu
        self.stage2 = stages[1]
        self.stage3 = stages[2]
        self.stage4 = stages[3]
        self.stage5 = stages[4]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(512, 6)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.constant_(self.fc.bias, 0)

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False
        return self

    def forward(self, ref, src):
        x = torch.cat([ref, src], dim=1)
        x = self.encoder(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = torch.flatten(self.pool(x), 1)
        out = self.fc(x)
        aa  = 0.01 * out[:, :3]
        t   = (0.01 * out[:, 3:]).unsqueeze(-1)
        R   = _batch_rodrigues(aa)
        pose = torch.zeros(x.shape[0], 4, 4, device=x.device)
        pose[:, :3, :3] = R
        pose[:, :3, 3:4] = t
        pose[:, 3, 3] = 1.0
        return pose
