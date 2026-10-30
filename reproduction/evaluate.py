"""Evaluate CTC checkpoints with official MSR preprocessing, CER and corruptions."""
import argparse
import copy
import hashlib
import json
import re
import time
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein
from torchvision.transforms.functional import gaussian_blur

from reproduction.common import ROOT, ctc_model, seed_everything
from tools.data import build_dataloader
from tools.utils.logging import get_logger


def normalize(text):
    return re.sub('[^a-zA-Z0-9]', '', text).lower()


def corrupt(image, kind, generator):
    pixels = (image + 1) / 2
    if kind == 'dark':
        pixels = pixels * 0.25
    elif kind == 'noise':
        pixels = (pixels + torch.randn(pixels.shape, device=pixels.device, generator=generator) * 0.1).clamp(0, 1)
    elif kind == 'blur':
        pixels = gaussian_blur(pixels, [5, 5], [1.5, 1.5])
    elif kind != 'clean':
        raise ValueError(kind)
    return pixels * 2 - 1


@torch.inference_mode()
def evaluate(model, cfg, decode, datasets, conditions=('clean',), limit_batches=0):
    model.eval()
    logger = get_logger('svtr-eval')
    results = []
    for datadir in datasets:
        local = copy.deepcopy(cfg)
        local['Eval']['dataset'].update(name='RatioDataSetTVResizeTest', data_dir_list=[str(datadir)])
        local['Eval']['loader']['batch_size_per_card'] = 128
        local['Eval']['sampler'].update(first_bs=128, fix_bs=False)
        loader = build_dataloader(local, 'Eval', logger)
        for condition in conditions:
            seed_everything(42)
            generator = torch.Generator(device='cuda').manual_seed(42)
            correct, errors, chars, count, strict_correct = 0, 0, 0, 0, 0
            for i, batch in enumerate(loader):
                image = corrupt(batch[0].cuda(), condition, generator)
                output = model(image)
                preds, targets = decode(output, [None, batch[1].numpy()])
                for (pred, _), (gt, _) in zip(preds, targets):
                    strict_correct += pred == gt
                    p, g = normalize(pred), normalize(gt)
                    correct += p == g
                    errors += Levenshtein.distance(p, g)
                    chars += len(g)
                    count += 1
                if limit_batches and i + 1 >= limit_batches:
                    break
            if not limit_batches and count != len(loader.dataset):
                raise AssertionError(f'Evaluation coverage mismatch: {count}/{len(loader.dataset)}')
            row = dict(dataset=str(Path(datadir).relative_to(ROOT / 'data')), condition=condition,
                       samples=count, dataset_samples=len(loader.dataset), correct=correct,
                       accuracy=correct / count, strict_accuracy=strict_correct / count,
                       character_errors=errors, characters=chars, cer=errors / max(chars, 1),
                       partial=bool(limit_batches))
            results.append(row)
            print(json.dumps(row), flush=True)
        del loader
    return results


@torch.inference_mode()
def latency(model):
    results = []
    for batch in [1, 128]:
        x = torch.randn(batch, 3, 32, 128, device='cuda')
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(50):
            model(x)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        results.append(dict(batch_size=batch, height=32, width=128, repeats=50,
                            batch_ms=elapsed * 1000 / 50, images_per_second=50*batch/elapsed,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    return {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'precision': 'fp32', 'scope': 'model only, CUDA synchronized, excludes preprocessing/decoding',
            'parameters': sum(p.numel() for p in model.parameters()), 'measurements': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', choices=['tiny', 'base'], default='tiny')
    parser.add_argument('--checkpoint')
    parser.add_argument('--suite', choices=['common', 'extended', 'all'], default='common')
    parser.add_argument('--conditions', nargs='+', default=['clean'])
    parser.add_argument('--limit-batches', type=int, default=0)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    seed_everything(42)
    checkpoint = args.checkpoint or str(ROOT / f'weights/{args.size}/best.pth')
    model, cfg, decode = ctc_model(args.size, checkpoint)
    model = model.cuda().eval()
    common = sorted((ROOT / 'data/evaluation').glob('*/data.mdb'))
    extra = sorted((ROOT / 'data/u14m').glob('*/data.mdb')) + sorted((ROOT / 'data/OST').glob('*/data.mdb'))
    paths = common if args.suite == 'common' else extra if args.suite == 'extended' else common + extra
    expected = {'common': 6, 'extended': 9, 'all': 15}[args.suite]
    if len(paths) != expected:
        raise RuntimeError(f'Download incomplete: {len(paths)}/{expected} LMDBs present')
    report = {'checkpoint': checkpoint, 'checkpoint_sha256': hashlib.file_digest(open(checkpoint, 'rb'), 'sha256').hexdigest(),
              'size': args.size, 'rows': evaluate(model, cfg, decode, [p.parent for p in paths], args.conditions, args.limit_batches),
              'efficiency': latency(model)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
