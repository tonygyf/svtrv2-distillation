"""Meaningful geometry, RNG and masked-gradient checks, CPU only."""
import random
import tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.structure_aux.data import StructurePairs
from reproduction.textzoom.structure_aux.targets import target_path, make_target
from reproduction.textzoom.structure_aux.head import StructureHead, edge_loss


def test_augmentation_replay_matches_official():
    original = OfficialPairs('train', seed=42)
    with tempfile.TemporaryDirectory() as td:
        # Identity image marker tests the entire active geometry chain, not only dimensions.
        indices = [0, 11, 63, 155, 302, 507, 909, 1203]
        from reproduction.textzoom.data import image
        for index in indices:
            split, row = original.items[index]
            im = image(split, row['index'], 'lr').convert('L')
            path = target_path(td, f"{split}/{row['index']:09d}"); path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, edge=np.asarray(im, np.float32)/255, valid=np.ones((im.height, im.width), np.float32))
        adapted = StructurePairs('train', td, seed=42)
        for epoch in (1, 7, 20):
            original.epoch = adapted.epoch = epoch
            for index in indices:
                py = random.getstate(); npstate = np.random.get_state(); ts = torch.get_rng_state()
                a = original[index]; b = adapted[index]
                assert torch.equal(a['lr'], b['lr']), (index, epoch, 'Changed main input')
                assert all(torch.equal(x, y) for x, y in zip(a['labels'], b['labels']))
                assert py == random.getstate() and np.array_equal(npstate[1], np.random.get_state()[1])
                assert torch.equal(ts, torch.get_rng_state())
                assert a['shape'] == tuple(b['edge'].shape[-2:])
                assert torch.isfinite(b['edge']).all() and b['edge_valid'].min() >= 0


def test_gradient_and_mask():
    torch.manual_seed(4); head = StructureHead(); features = torch.randn(2,256,4,32,requires_grad=True)
    edge = torch.rand(2,1,32,128); valid = torch.ones_like(edge); valid[1] = 0
    loss, keep = edge_loss(head(features), edge, valid)
    loss.sum().backward()
    assert keep.tolist() == [True, False]
    assert features.grad[0].abs().sum() > 0 and features.grad[1].abs().sum() == 0
    assert sum(p.numel() for p in head.parameters()) == 17025
    # A known translated image must be aligned by a bounded native-coordinate translation.
    arr = np.zeros((32,128), np.uint8); arr[8:24,20:28] = 255; arr[12:22,61:81] = 190
    from PIL import ImageChops
    im = Image.fromarray(arr).convert('RGB'); shifted = ImageChops.offset(im, 3, 1)
    _, mask, report = make_target(im, shifted)
    assert report['correlation_after'] >= report['correlation_before']
    assert report['accepted'] and mask.mean() > .65




def test_dctc_safe_detached_alignment():
    from reproduction.textzoom.structure_aux.ctc import dctc_aux
    torch.manual_seed(17)
    logits=torch.randn(3,5,6,requires_grad=True)
    targets=torch.tensor([[1,2,0,0],[2,2,3,0],[1,1,1,1]])
    lengths=torch.tensor([2,3,4])
    loss=dctc_aux(logits,targets,lengths)
    assert logits.grad is None and torch.isfinite(loss).all() and loss[2]==0
    loss.sum().backward()
    assert logits.grad[:2].abs().sum()>0 and logits.grad[2].abs().sum()==0


if __name__ == '__main__':
    test_augmentation_replay_matches_official(); test_gradient_and_mask(); test_dctc_safe_detached_alignment(); print('structure checks passed')
