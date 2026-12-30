"""Patch-conditioned pressure and velocity fields."""

import torch
from monai.networks.nets import ResNetFeatures
from torch import nn


def _group_norm(module):
    for name, layer in module.named_children():
        if isinstance(layer, nn.BatchNorm3d):
            norm = nn.GroupNorm(32, layer.num_features)
            with torch.no_grad():
                norm.weight.copy_(layer.weight)
                norm.bias.copy_(layer.bias)
            setattr(module, name, norm)
        else:
            _group_norm(layer)


class Med3DBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_stem = nn.Conv3d(2, 1, 1, bias=False)
        self.encoder = ResNetFeatures(
            model_name="resnet18", pretrained=False, spatial_dims=3, in_channels=1
        )
        _group_norm(self.encoder)
        self.out_proj = nn.Linear(512, 512)

    def forward(self, image, mask):
        x = self.pre_stem(torch.cat((image, mask), dim=1))
        return self.out_proj(self.encoder(x)[-1].mean(dim=(2, 3, 4)))


class PointNorm(nn.LayerNorm):
    """Normalize channels independently at each query point."""

    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def _block(channels_in, channels_out):
    return nn.Conv1d(channels_in, channels_out, 1), PointNorm(channels_out), nn.SiLU()


class PointNetEncoder(nn.Module):
    def __init__(self, local_dim, global_dim):
        super().__init__()
        self.mlp1 = nn.Sequential(*_block(4, 64), *_block(64, 64))
        self.mlp2 = nn.Sequential(*_block(64, 128), *_block(128, local_dim))
        self.mlp_global = nn.Sequential(*_block(local_dim, 512), *_block(512, global_dim))

    def local(self, coords):
        return self.mlp2(self.mlp1(coords.transpose(1, 2)))

    def forward(self, coords):
        local = self.local(coords)
        # Hold the support cloud fixed when differentiating the field at a query.
        support = self.local(coords.detach()) if coords.requires_grad else local
        return local, self.mlp_global(support).max(dim=2).values


class FusionHead(nn.Module):
    def __init__(self, local_dim, global_dim, img_dim):
        super().__init__()
        self.ptg_proj = nn.Linear(global_dim, 256)
        self.img_proj = nn.Linear(img_dim, 256)
        self.mlp = nn.Sequential(
            *_block(local_dim + 512, 256),
            nn.Identity(),  # Preserve layer indices in existing checkpoints.
            *_block(256, 128),
            nn.Conv1d(128, 4, 1),
        )

    def forward(self, local, cloud, image):
        cond = torch.cat((self.ptg_proj(cloud), self.img_proj(image)), dim=1)
        features = torch.cat((local, cond.unsqueeze(-1).expand(-1, -1, local.size(2))), dim=1)
        return self.mlp(features).transpose(1, 2)


class CoronaryFlowPINN(nn.Module):
    """Map (t, x, y, z) to (p, u, v, w) in dimensionless units."""

    def __init__(self):
        super().__init__()
        self.img_backbone = Med3DBackbone()
        self.pointnet = PointNetEncoder(256, 1024)
        self.head = FusionHead(256, 1024, 512)

    def forward(self, image, mask, coords):
        img = self.img_backbone(image, mask)
        local, cloud = self.pointnet(coords)
        return self.head(local, cloud, img)
