"""Character-frequency supervision on the pretrained RCTC sequence."""
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class CountRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        classifier = base.decoder.ctc_decoder.fc
        self.alphabet = classifier.out_features - 1
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 9001)
            self.counter = nn.Linear(classifier.in_features, self.alphabet * 2)
        classifier.register_forward_pre_hook(self.capture)
        self.count_logits = None

    @property
    def replacement(self):
        return self.counter

    def capture(self, module, inputs):
        if self.training:
            self.count_logits = self.counter(inputs[0].mean(dim=1)).reshape(-1, 2, self.alphabet)

    def count_loss(self, targets, lengths):
        logits, self.count_logits = self.count_logits, None
        positions = torch.arange(targets.shape[1], device=targets.device)
        valid = positions[None] < lengths[:, None]
        counts = torch.zeros((targets.shape[0], self.alphabet + 1), device=targets.device)
        counts.scatter_add_(1, targets.long(), valid.float())
        present = torch.stack((counts[:, 1:] >= 1, counts[:, 1:] >= 2), dim=1)
        terms = F.binary_cross_entropy_with_logits(logits.float(), present.float(), reduction='none')
        positive = (terms * present).sum(2) / present.sum(2).clamp_min(1)
        negative = (terms * ~present).sum(2) / (~present).sum(2).clamp_min(1)
        return ((positive + negative) / (1 + present.any(2))).mean(1)
