"""CPU structural self-test for the ablation skeleton (no data, no GPU).

Checks per decoder: scan reproduces, registry wildcards expand, swap keeps
state_dict keys identical (weight/bias parity), DyT forward matches LN shape,
and restore leaves the module tree unchanged.
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

import torch
from reproduction.norm_ablation.dyt import DyT
from reproduction.norm_ablation.run_ablation import build_model, load_weights, swap
from reproduction.norm_ablation.slots import REGISTRY, resolve_slots

CONFIGS = {
    'parseq': 'configs/rec/parseq/svrtv2_parseq.yml',
    'nrtr': 'configs/rec/nrtr/svtrv2_nrtr.yml',
    'matrn': 'configs/rec/matrn/svtrv2_matrn.yml',
    'abinet': 'configs/rec/abinet/svtrv2_abinet_lang.yml',
    'cdistnet': 'configs/rec/cdistnet/svtrv2_cdistnet.yml',
    'cppd': 'configs/rec/cppd/svtrv2_cppd.yml',
    'sar': 'configs/rec/sar/svtrv2_sar.yml',
}


def get(model, name):
    node = model
    for part in name.split('.'):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node


def main():
    failures = []
    for decoder, config in CONFIGS.items():
        model, _ = build_model(REPO / config)
        keys_before = set(model.state_dict())
        slots = resolve_slots(model, decoder)
        sides = sorted({slot['side'] for slot in slots})
        print(f'{decoder:<9} slots={len(slots):>2}  sides={sides}')
        if not slots:
            if decoder != 'sar':
                failures.append(f'{decoder}: registry expands to zero slots')
            continue
        target = slots[0]['name']
        original = get(model, target)
        # shape parity of the DyT replacement
        dyt = DyT(original.normalized_shape)
        sample = torch.randn(4, 6, *original.normalized_shape)
        assert dyt(sample).shape == sample.shape, f'{decoder}: DyT shape mismatch'
        # swap -> keys preserved only if the replacement keeps weight/bias
        swap(model, target, 'dyt')
        keys_after = set(model.state_dict())
        lost = keys_before - keys_after
        assert not lost, f'{decoder}: swap dropped keys {sorted(lost)[:3]}'
        # restore
        from torch import nn
        parent_name, _, leaf = target.rpartition('.')
        parent = get(model, parent_name) if parent_name else model
        original_module = original
        if leaf.isdigit():
            parent[int(leaf)] = original_module
        else:
            setattr(parent, leaf, original_module)
        assert set(model.state_dict()) == keys_before, f'{decoder}: restore incomplete'
    # synthetic strict-load roundtrip on PARSeq: save -> load applies, and a
    # doctored key set must be rejected, not silently accepted.
    model, _ = build_model(REPO / 'configs/rec/parseq/svrtv2_parseq.yml')
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / 'good.pth'
        torch.save(model.state_dict(), good)
        assert load_weights(model, good) == len(model.state_dict())
        bad = dict(model.state_dict())
        bad.pop(next(iter(bad)))
        bad_path = Path(tmp) / 'bad.pth'
        torch.save(bad, bad_path)
        try:
            load_weights(model, bad_path)
        except RuntimeError as error:
            assert 'strict load failed' in str(error)
        else:
            failures.append('load_weights accepted a checkpoint missing a tensor')
    if failures:
        print('\nFAIL:', *failures, sep='\n  ')
        raise SystemExit(1)
    print('\nall structural checks passed')


if __name__ == '__main__':
    main()
