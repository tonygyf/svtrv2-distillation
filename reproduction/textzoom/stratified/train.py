"""Matched four-arm SVTRv2 evaluation on the frozen Dev split."""
import argparse
from itertools import count
from collections import defaultdict
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from reproduction.analysis.blank_audit.core import score
from reproduction.common import ROOT, ctc_model, seed_everything
from reproduction.textzoom.aligned.components import (
    GeometryBatchSampler, OfficialPairs, collate, official_components, optimizer_for,
)
from reproduction.textzoom.data import image
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import read, save
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.fused_necks.model import NeckRecognizer
from reproduction.textzoom.long_dev.train import (DECLINE, MONITOR_START, PATIENCE, PLATEAU_SPAN, WINDOW, plateau_step)
from reproduction.textzoom.order_controls.quality import auxiliary_input
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.train import sequence_kd
from reproduction.textzoom.transfer_control import kd_schedule
from .split import AUDIT, MANIFEST, TEST, TRAIN, sample_id, sha

ARMS = ('original', 'reverse', 'reverse_tiny', 'tiny', 'fused')
SEEDS = (42, 43, 44)
MR = .1875
WEIGHTS = ROOT / 'weights/tiny/best.pth'
RUNS = ROOT / 'reproduction/runs/textzoom-stratified-20261127'


class FrozenPairs(OfficialPairs):
    def __init__(self, part, seed, manifest):
        super().__init__('train' if part == 'train' else 'dev', seed=seed)
        source = TRAIN if part in ('train', 'dev') else (part,)
        allowed = {r['id'] for r in manifest['records']['test' if part in TEST else part]
                   if r['original_split'] in source}
        assert sha(AUDIT) == manifest['data_audit_sha256']
        audit = read(AUDIT)['splits']
        self.items = [(split, row) for split in source for row in audit[split]
                      if sample_id(split, row) in allowed]
        assert len(self.items) == len(allowed)
        self.partition = part

    def __getitem__(self, index):
        if self.partition == 'train':
            return super().__getitem__(index)
        split, row = self.items[index]
        lr = image(split, row['index'], 'lr')
        ratio = max(1, min(12, round(lr.width / lr.height)))
        out = self.resizer.resize_norm_img({'image': lr}, ratio, padding=False)['image']
        return out, sample_id(split, row), row['word']


def collate_eval(items):
    groups = defaultdict(list)
    for item in items:
        groups[tuple(item[0].shape)].append(item)
    return [(torch.stack(xs), ids, words) for xs, ids, words in
            (zip(*group) for group in groups.values())]


def f1(rows):
    matched = sum(r['characters'] - r['substitutions'] - r['deletions'] for r in rows)
    total = sum(r['characters'] + r['predicted_characters'] for r in rows)
    return 200 * matched / total


@torch.inference_mode()
def evaluate(model, decoder, data):
    model.eval()
    rows = []
    loader = DataLoader(data, batch_size=128, num_workers=4, collate_fn=collate_eval,
                        generator=torch.Generator().manual_seed(0))
    device = next(model.parameters()).device
    for groups in loader:
        for x, ids, words in groups:
            preds = decode_logits(model(x.to(device)), decoder.character)
            rows.extend(score(key, truth, pred) for key, truth, pred in zip(ids, words, preds, strict=True))
    assert len(rows) == len({r['sample_id'] for r in rows}) == len(data)
    return rows


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    out = RUNS / f'{args.arm}-s{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(MANIFEST)
    course = args.arm in ('reverse', 'reverse_tiny', 'fused')
    distill = args.arm in ('tiny', 'reverse_tiny')
    config = dict(method=args.arm, seed=args.seed, epochs=None, split_sha256=sha(MANIFEST),
                  weights_sha256=sha(WEIGHTS), train_code_sha256=sha(__file__),
                  selection='earliest maximum Dev character micro F1', batch_size=128,
                  mr_fraction=MR, course='LR E1-10, MR E11-20, HR E21+' if course else None,
                  kd='frozen official Tiny HR E3-B K4 KD' if distill else None,
                  stop=dict(start=MONITOR_START, window=WINDOW, range_pp=PLATEAU_SPAN,
                            decline_pp=DECLINE, patience=PATIENCE),
                  lr=dict(warmup_epochs=1.5, decay_per_epoch=.97, floor_fraction=.15),
                  neck='SAFM -> LSK' if args.arm == 'fused' else None)
    if (out / 'config.json').exists():
        assert read(out / 'config.json') == config
    else:
        save(out / 'config.json', config)
    if (out / 'complete.json').exists():
        return

    seed_everything(args.seed)
    model, objective, decoder, cfg = official_components()
    if args.arm == 'fused':
        model = NeckRecognizer(model, 'safm_lsk', args.seed)
    model.cuda()
    data = FrozenPairs('train', args.seed, manifest)
    dev = FrozenPairs('dev', args.seed, manifest)
    sampler = GeometryBatchSampler(data.items, args.seed)
    opt, _ = optimizer_for(model, cfg, 30, len(sampler))
    peak = cfg['Optimizer']['lr'] * 128 / 1024
    warmup = int(1.5 * len(sampler))
    for group in opt.param_groups:
        group['initial_lr'] = peak

    def lr_factor(step):
        if step < warmup:
            return .04 + .96 * step / warmup
        return max(.15, .97 ** ((step - warmup) / len(sampler)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    teacher, cache = None, {}
    if distill:
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        teacher, _, teacher_decoder = ctc_model('tiny', WEIGHTS)
        assert teacher_decoder.character == decoder.character
        teacher.cuda().eval().requires_grad_(False)
        teacher.decoder.fc.register_forward_hook(lambda module, inputs, logits: cache.update(logits=logits.detach()))
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)

    history = []
    plateau = dict(plateau_f1=None, decline_epochs=0, median_f1=None)
    if (out / 'last.pth').exists():
        state = torch.load(out / 'last.pth', map_location='cpu', weights_only=False)
        assert state['config'] == config
        model.load_state_dict(state['state_dict'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        history, plateau = state['history'], state['plateau']

    for epoch in count(len(history) + 1) if plateau['decline_epochs'] < PATIENCE else ():
        model.train()
        data.epoch = epoch
        sampler.seed = args.seed + epoch
        loader = DataLoader(data, batch_sampler=sampler, num_workers=4, collate_fn=collate,
                            generator=torch.Generator().manual_seed(sampler.seed))
        rng = torch.Generator(device='cuda').manual_seed(sampler.seed)
        for batch, groups in enumerate(loader):
            n = sum(len(g['id']) for g in groups)
            tokens = sum(int((g['labels'][3] + g['labels'][6]).sum()) for g in groups)
            prepared = []
            denominator = 0.
            opt.zero_grad(set_to_none=True)
            for group in groups:
                hr = group['hr'].cuda() if course or teacher is not None else None
                raw = weights = None
                if teacher is not None:
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        teacher(hr)
                    raw = cache.pop('logits')
                    weights, _ = reliability(raw, group['word'], decoder.character, 'confidence')
                    denominator += float(weights.sum())
                prepared.append((group, hr, raw, weights))
            step = (epoch - 1) * len(sampler) + batch
            coeff, _ = kd_schedule('e3b' if teacher is not None else 'supervised', step, len(sampler))
            for group, hr, raw, weights in prepared:
                labels = [v.cuda() for v in group['labels']]
                x = group['lr'].cuda()
                pred, loss, _, _ = supervised_loss(model, objective, cfg, x, labels, n, tokens)
                if raw is not None:
                    kd = sequence_kd(pred['ctc_pred'], raw, 4, rng, reduction='none')
                    kd_loss = coeff * (kd * weights).sum() / max(denominator, 1e-12)
                    loss = loss + (2 * kd_loss if course else kd_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite main loss')
                (loss * (.5 if course else 1.)).backward()
                if course:
                    aux, _, _ = auxiliary_input(hr, x, min(epoch, 30), MR, 'reverse', group['id'], {}, None)
                    _, loss, _, _ = supervised_loss(model, objective, cfg, aux, labels, n, tokens)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite auxiliary loss')
                    (.5 * loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            scheduler.step()

        result = dict(epoch=epoch, dev_f1=f1(evaluate(model, decoder, dev)))
        improved = not history or result['dev_f1'] > max(r['dev_f1'] for r in history)
        history.append(result)
        if epoch >= MONITOR_START:
            values = [r['dev_f1'] for r in history[max(MONITOR_START - 1, epoch - WINDOW):]]
            plateau = plateau_step(values, plateau)
        result.update(plateau)
        checkpoint = dict(config=config, state_dict=model.state_dict(), history=history, plateau=plateau)
        if improved:
            save_checkpoint(out / 'best.pth', dict(**checkpoint, selected=result))
        save_checkpoint(out / 'last.pth', dict(**checkpoint, optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(), numpy_rng=np.random.get_state()))
        save(out / 'dev.json', history)
        print(args.arm, args.seed, result, flush=True)
        if plateau['decline_epochs'] >= PATIENCE:
            break

    save(out / 'dev.json', history)
    best = max(history, key=lambda r: r['dev_f1'])
    save(out / 'complete.json', dict(**config, selected=best, stopped_epoch=history[-1]['epoch'], reason='sustained_decline', best_sha256=sha(out / 'best.pth')))


if __name__ == '__main__':
    main()
