"""A removable auxiliary head; no modification to inference features or logits."""
import torch
from torch import nn
import torch.nn.functional as F


class StructureHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(256, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 3, padding=1))


def edge_loss(prediction, edge, valid):
    edge = F.interpolate(edge.float(), prediction.shape[-2:], mode='area')
    valid = F.interpolate(valid.float(), prediction.shape[-2:], mode='area')
    # Fractional coverage weights prevent augmentation borders becoming zero targets.
    pixel = F.smooth_l1_loss(prediction.float().sigmoid(), edge, reduction='none')
    numerator = (pixel*valid).flatten(1).sum(1)
    denominator = valid.flatten(1).sum(1)
    per_sample = numerator/denominator.clamp_min(1e-8)
    keep = denominator > 0
    return per_sample, keep
