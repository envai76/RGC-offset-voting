"""The four-head network of method 08 (identical layer names, so existing checkpoints load with strict=True)."""
import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


class ConvHead(nn.Module):
    def __init__(self, c, o):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.InstanceNorm2d(c), nn.GELU(),
                                 nn.Conv2d(c, c // 2, 3, padding=1, bias=False), nn.InstanceNorm2d(c // 2), nn.GELU(),
                                 nn.Conv2d(c // 2, o, 1))

    def forward(self, x):
        return self.net(x)


class FourHeadOffsetScaleModel(nn.Module):
    def __init__(self, in_channels=1, feature_size=48, max_offset=64., use_checkpoint=True):
        super().__init__()
        self.max_offset = float(max_offset)
        self.backbone = SwinUNETR(spatial_dims=2, in_channels=in_channels, out_channels=feature_size, feature_size=feature_size,
                                  depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24], use_checkpoint=use_checkpoint)
        self.refine = nn.Sequential(nn.Conv2d(feature_size, feature_size, 3, padding=1, bias=False), nn.InstanceNorm2d(feature_size),
                                    nn.GELU(), nn.Conv2d(feature_size, feature_size, 3, padding=1))
        self.mask_head = ConvHead(feature_size, 1)
        self.centroid_head = ConvHead(feature_size, 1)
        self.offset_head = ConvHead(feature_size, 2)
        self.scale_head = ConvHead(feature_size, 1)

    def forward(self, x):
        f = self.backbone(x)
        f = f + self.refine(f)
        return {'mask': self.mask_head(f), 'centroid': self.centroid_head(f),
                'offset': torch.tanh(self.offset_head(f)) * self.max_offset, 'scale': torch.sigmoid(self.scale_head(f))}


def reset_module(module):
    for child in module.modules():
        if hasattr(child, 'reset_parameters'):
            child.reset_parameters()


def load_checkpoint_model(path, device, weights='ema_state_dict'):
    model = FourHeadOffsetScaleModel().to(device)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload[weights], strict=True)
    model.eval().requires_grad_(False)
    return model, payload
