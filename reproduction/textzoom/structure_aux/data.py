"""Replay only actual PARSeq geometry; preserve the official LR tensor and RNG."""
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from reproduction.textzoom.aligned.components import OfficialPairs, collate
from reproduction.textzoom.structure_aux.targets import target_path

GEOMETRY = {'Rotate', 'ShearX', 'ShearY', 'TranslateXRel', 'TranslateYRel'}


class ReplayGeometry:
    def __init__(self, function, owner):
        self.function, self.owner = function, owner

    def __call__(self, image, *args, **kwargs):
        before = random.getstate()
        output = self.function(image, *args, **kwargs)
        after = random.getstate()
        replay_kwargs = dict(kwargs, fillcolor=0)
        try:
            replayed = []
            for target in self.owner._targets:
                random.setstate(before)
                replayed.append(self.function(target, *args, **replay_kwargs))
            self.owner._targets = replayed
        finally:
            random.setstate(after)
        return output


class StructurePairs(OfficialPairs):
    def __init__(self, partition, cache, seed=42, augment=True):
        super().__init__(partition, seed, augment)
        self.cache = Path(cache)
        if self.augment is not None:
            for op in self.augment.transforms.ops:
                if op.name in GEOMETRY:
                    op.aug_fn = ReplayGeometry(op.aug_fn, self)

    def __getitem__(self, index):
        split, entry = self.items[index]
        sample_id = f"{split}/{entry['index']:09d}"
        with np.load(target_path(self.cache, sample_id)) as z:
            native = [Image.fromarray(z[k].astype(np.float32)) for k in ('edge', 'valid')]
        self._targets = [x.copy() for x in native]
        row = super().__getitem__(index)
        if row['augmentation_fallback']:
            self._targets = native
        h, w = row['shape']
        row['edge'], row['edge_valid'] = [torch.from_numpy(np.array(x.resize((w, h), Image.Resampling.BILINEAR), copy=True)).clamp_(0, 1)[None] for x in self._targets]
        self._targets = []
        return row


def structure_collate(rows):
    groups = collate(rows)
    by_id = {r['id']:r for r in rows}
    for g in groups:
        for name in ('edge', 'edge_valid'):
            g[name] = torch.stack([by_id[key][name] for key in g['id']])
    return groups
