"""Inference-time normalization ablation across OpenOCR-family STR decoders.

Phase 1 (this script, no training): swap one norm slot at a time on a FROZEN
checkpoint and run the same paired eval — the SMTR 推理消融 methodology applied
to PARSeq/SAR/NRTR/CDistNet/MATRN/ABINet/CPPD. Confirms which side (query vs
content/vision) is load-bearing in each architecture before any retraining.

Phase 2 (later, one GPU-day per model per seed): replace the top load-bearing
slot with DyT and fine-tune three seeds — reuses the cppd TextZoom protocol.

Usage (repo root):
    python reproduction/norm_ablation/run_ablation.py --mode scan \
        --config configs/rec/parseq/svrtv2_parseq.yml
    python reproduction/norm_ablation/run_ablation.py --mode ablate \
        --config configs/rec/parseq/svrtv2_parseq.yml \
        --checkpoint <best.pth> --decoder parseq --slots norm_c norm_q \
        --swap identity --eval-yaml <dev eval overrides>

Status: SKELETON. The scan/swap/reporting parts are implemented; the eval
invocation is stubbed at run_eval() and must be wired to tools/engine.trainer
(GPU required) and verified once a card is free. Do not cite numbers from this
file until run_eval returns real metrics.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

from reproduction.norm_ablation.dyt import DyT
from reproduction.norm_ablation.slots import REGISTRY, resolve_slots, scan_norms

RESULTS = REPO / 'reproduction/norm_ablation/results'


def build_model(config_path, out_channels=None):
    """Instantiate the architecture on CPU, exactly as tools/engine/trainer.py does.

    CPU only: no checkpoint, no data, no GPU. Used by scan mode and by ablate
    mode's slot resolution before weights are loaded.
    """
    from tools.engine.config import Config
    from openrec.modeling import build_model
    cfg = Config(str(config_path))
    if out_channels is not None:
        cfg.cfg['Architecture']['Decoder']['out_channels'] = out_channels
    elif cfg.cfg['Architecture']['Decoder'].get('out_channels') is None:
        cfg.cfg['Architecture']['Decoder']['out_channels'] = 96  # dummy for scan only
    return build_model(cfg.cfg['Architecture']), cfg


def scan_table(model):
    """Every norm-like node, with class, shape and parameter count."""
    rows = []
    for name, module in scan_norms(model):
        shape = getattr(module, 'normalized_shape', None) or getattr(module, 'num_features', None)
        params = sum(p.numel() for p in module.parameters())
        rows.append(dict(name=name, cls=type(module).__name__, shape=str(shape), params=params))
    return rows


def load_weights(model, checkpoint):
    """Strict-load a checkpoint, reporting every missing/unexpected key.

    The SMTR standard is a strict load (all tensors matched); mirror it here so
    an ablation can never silently run on a half-loaded model.
    """
    import torch
    params = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if isinstance(params, dict) and 'state_dict' in params:
        params = params['state_dict']
    if not isinstance(params, dict):
        raise TypeError(f'{checkpoint}: expected a state_dict, got {type(params)}')
    params = {key.removeprefix('module.'): value for key, value in params.items()}
    own = model.state_dict()
    missing = sorted(set(own) - set(params))
    unexpected = sorted(set(params) - set(own))
    shape = sorted(key for key in set(own) & set(params) if own[key].shape != params[key].shape)
    if missing or unexpected or shape:
        raise RuntimeError(f'{checkpoint}: strict load failed\n'
                           f'  missing {len(missing)}: {missing[:4]}\n'
                           f'  unexpected {len(unexpected)}: {unexpected[:4]}\n'
                           f'  shape {len(shape)}: {shape[:4]}')
    model.load_state_dict(params)
    return len(params)


def build_trainer(cfg, checkpoint):
    """Same-mode eval trainer with a strict-loaded checkpoint.

    Uses tools/engine/trainer.py's Trainer(mode='eval') interface.
    Loads checkpoint strictly (SMTR standard) and returns ready-to-eval trainer.
    """
    from tools.engine.trainer import Trainer
    trainer = Trainer(cfg, mode='eval', task='rec')
    # Strict load the checkpoint
    load_weights(trainer.model, checkpoint)
    return trainer


def swap(model, name, mode):
    """Replace one norm module in place; returns the original for restore."""
    parent = model
    parts = name.split('.')
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    original = parent[int(last)] if last.isdigit() else getattr(parent, last)
    if mode == 'identity':
        from torch import nn
        replacement = nn.Identity()
    elif mode == 'dyt':
        replacement = DyT(original.normalized_shape if hasattr(original, 'normalized_shape')
                          else original.weight.shape)
    else:
        raise ValueError(mode)
    if last.isdigit():
        parent[int(last)] = replacement
    else:
        setattr(parent, last, replacement)
    return original


def run_eval(trainer, tag, output_dir):
    """Run one eval and save aggregate metrics + per-slot results.

    Calls trainer.eval() and writes JSON report with metrics and tag.
    Per-image predictions are available through trainer.eval_class.results.
    """
    metrics = trainer.eval()
    result = dict(
        tag=tag,
        metrics=metrics,
    )
    output_path = output_dir / f"{tag}.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return metrics


def paired_report(output_dir, baseline_tag):
    """Aggregate paired deltas vs the baseline run across slot runs."""
    rows = []
    for path in sorted(output_dir.glob('slot-*.json')):
        data = json.loads(path.read_text())
        if data.get('tag') == baseline_tag:
            continue
        rows.append(data)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['scan', 'ablate'], required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--decoder', default=None, help='REGISTRY key, e.g. parseq')
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--slots', nargs='*', default=None, help='substring filters on module names')
    parser.add_argument('--swap', choices=['identity', 'dyt'], default='identity')
    parser.add_argument('--baseline-tag', default='baseline')
    args = parser.parse_args()

    if args.mode == 'scan':
        model, _ = build_model(args.config)
        rows = scan_table(model)
        output = RESULTS / f"scan-{args.decoder or args.config.stem}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        for row in rows:
            print(f"{row['name']:<58} {row['cls']:<12} {row['shape']:<16} {row['params']:>7} params")
        print(f"\n{len(rows)} norm nodes -> {output}")
        return

    # Ablate mode
    if not args.checkpoint:
        raise ValueError('--checkpoint required for ablate mode')
    if not args.decoder:
        raise ValueError('--decoder required for ablate mode')

    model, cfg = build_model(args.config)
    trainer = build_trainer(cfg, args.checkpoint)
    model = trainer.model

    output = RESULTS / args.decoder
    output.mkdir(parents=True, exist_ok=True)

    pristine_state = copy.deepcopy(model.state_dict())

    # Baseline: original frozen eval
    try:
        print(f"Running baseline eval...")
        baseline_metrics = run_eval(trainer, tag='baseline', output_dir=output)
        print(f"Baseline {args.baseline_tag}: {baseline_metrics}")
    except Exception as e:
        print(f"Baseline eval failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Slot-wise ablation
    for slot in resolve_slots(model, args.decoder, args.slots):
        try:
            print(f"Testing slot: {slot['name']} with {args.swap}...")
            original = swap(model, slot['name'], args.swap)
            run_eval(trainer, tag=f"slot-{slot['name']}-{args.swap}", output_dir=output)
            print(f"  ✓ {slot['name']}")
        except Exception as e:
            print(f"  ✗ {slot['name']}: {e}")
        finally:
            model.load_state_dict(pristine_state)  # restore frozen weights

    print(f"\nAblation results saved to {output}")


if __name__ == '__main__':
    main()
