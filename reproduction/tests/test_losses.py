"""Numerical checks against authors' scalar losses and CTC edge cases."""
import importlib.util
import itertools
from pathlib import Path
import types
import sys

import torch
from torch.nn import functional as F

from reproduction.losses import forced_align, kd_frames, rld_frames, skd_direction, distillation_loss


def reference(name):
    # Upstream Distiller classes are irrelevant to the standalone scalar losses.
    package = types.ModuleType('reference'); package.__path__ = []
    sys.modules['reference'] = package
    for module in ['_base', 'distiller']:
        stub = types.ModuleType('reference.' + module); stub.Distiller = object
        sys.modules[stub.__name__] = stub
    path = Path(__file__).resolve().parents[1] / 'references' / f'{name}.py'
    spec = importlib.util.spec_from_file_location('reference.' + name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def collapse(path):
    return [x for x, _ in itertools.groupby(path) if x]


def main():
    torch.manual_seed(42)
    s = torch.randn(8, 7, requires_grad=True)
    t = torch.randn(8, 7)
    y = torch.arange(8) % 7
    actual = rld_frames(s, t, y).mean()
    expected = reference('RLD').rld_loss(s, t, y, 1., 8., 4., False, 1.)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, s, retain_graph=True)[0],
                               torch.autograd.grad(expected, s)[0])
    torch.testing.assert_close(kd_frames(s, t).mean(),
        F.kl_div((s/4).log_softmax(-1), (t/4).softmax(-1), reduction='batchmean') * 16)
    # Official code uses Gram/C; paper uses unscaled Gram. Verify both explicitly.
    expected = reference('SKD').SKD_loss(s, t, .1)
    torch.testing.assert_close(skd_direction(s, t, gram_scale=7), expected)
    torch.testing.assert_close(torch.autograd.grad(skd_direction(s, t, gram_scale=7), s)[0],
                               torch.autograd.grad(expected, s)[0], atol=1e-6, rtol=1e-4)
    identical = skd_direction(s, s.detach()); identical.backward()
    assert torch.isfinite(s.grad).all() and identical == 0
    assert skd_direction(s[:1], t[:1]) == 0

    # Exhaustive path enumeration verifies Viterbi optimality and repeated labels.
    for transcript in [[1], [1, 1], [1, 2]]:
        logits = torch.randn(1, 4, 3)
        path = forced_align(logits, torch.tensor([transcript]), torch.tensor([len(transcript)]))[0].tolist()
        assert collapse(path) == transcript
        scores = logits.log_softmax(-1)[0]
        candidates = [p for p in itertools.product(range(3), repeat=4) if collapse(p) == transcript]
        best = max(sum(scores[i, p[i]] for i in range(4)).item() for p in candidates)
        score = sum(scores[i, path[i]] for i in range(4)).item()
        assert abs(score - best) < 1e-5
    labels = torch.tensor([[1, 1, 0], [2, 1, 2]])
    lengths = torch.tensor([2, 3])
    for method in ['kd', 'rld', 'skd', 'rld_skd']:
        s = torch.randn(2, 8, 4, requires_grad=True)
        t = torch.randn(2, 8, 4, requires_grad=True)
        losses = distillation_loss(s, t, labels, lengths, method)
        sum(losses.values()).backward()
        assert torch.isfinite(s.grad).all() and t.grad is None
        assert all(torch.isfinite(v) for v in losses.values())
    extreme = torch.tensor([[[1000., -1000., -1000.]]], requires_grad=True)
    loss = rld_frames(extreme, -extreme.detach(), torch.tensor([[1]])).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(extreme.grad).all()
    try:
        forced_align(torch.randn(1, 1, 3), torch.tensor([[1, 1]]), torch.tensor([2]))
    except ValueError:
        pass
    else:
        raise AssertionError('Impossible repeated-character alignment accepted')
    s = torch.randn(1, 1, 3, requires_grad=True)
    skipped = distillation_loss(s, torch.randn_like(s), torch.tensor([[1, 1]]), torch.tensor([2]), 'rld_skd')
    sum(skipped.values()).backward()
    assert s.grad is not None and s.grad.abs().sum() == 0
    print('PASS: RLD/KD/SKD values and gradients, CTC exhaustive paths, repeated labels, blank, B=1, extreme logits, teacher stop-gradient')


if __name__ == '__main__':
    main()
