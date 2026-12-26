"""Uncapped TextZoom training dedicated to exploratory Dev837 curves."""
import argparse
from itertools import count
import json
import random
from statistics import median
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from reproduction.analysis.blank_audit.core import metrics, score
from reproduction.common import ROOT, ctc_model, seed_everything
from reproduction.textzoom.aligned.components import (
    GeometryBatchSampler, OfficialPairs, collate, official_components, optimizer_for,
)
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.fused_necks.model import NeckRecognizer
from reproduction.textzoom.order_controls.quality import auxiliary_input
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.train import digest, sequence_kd
from reproduction.textzoom.transfer_control import kd_schedule


LABELS = {
    'original': '原版·单低清',
    'reverse': '反向课程',
    'tiny': '反向课程＋Tiny蒸馏',
    'fused': '反向课程＋SAFM＋LSK',
}
CALIBRATION = ROOT / 'reproduction/results/textzoom/staged-aux/mr-calibration.json'
WINDOW = 5
PLATEAU_SPAN = .35
DECLINE = .60
PATIENCE = 4
MONITOR_START = 21


def plateau_step(history, state):
    """Look for a stable level and sustained decline at the final course phase."""
    tail = history[-WINDOW:]
    if len(tail) != WINDOW:
        return state
    center = median(tail)
    anchor = state['plateau_f1']
    streak = state['decline_epochs']
    if max(tail) - min(tail) <= PLATEAU_SPAN and (anchor is None or center > anchor):
        anchor = center
    if anchor is not None and center >= anchor + DECLINE:
        anchor = None
    streak = streak + 1 if anchor is not None and anchor - center >= DECLINE - 1e-9 else 0
    return dict(plateau_f1=anchor, decline_epochs=streak, median_f1=center)


@torch.inference_mode()
def evaluate(model, decoder, loader):
    model.eval()
    rows = []
    for groups in loader:
        for group in groups:
            preds = decode_logits(model(group['lr'].cuda()), decoder.character)
            rows.extend(score(key, truth, pred) for key, truth, pred in
                        zip(group['id'], group['word'], preds, strict=True))
    assert len(rows) == len({row['sample_id'] for row in rows}) == 837
    result = metrics(rows)
    matched = result['characters'] - result['substitutions'] - result['deletions']
    result['f1'] = 200 * matched / (result['characters'] + result['predicted_characters'])
    return result, rows


def write_predictions(path, rows):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=LABELS, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'completed.json').exists():
        return

    seed_everything(args.seed)
    model, objective, decoder, cfg = official_components()
    initial = digest(model)
    if args.arm == 'fused':
        model = NeckRecognizer(model, 'safm_lsk', args.seed)
    model.cuda()
    parameters = tuple(model.parameters())
    teacher = None
    cache = {}
    if args.arm == 'tiny':
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        teacher, _, teacher_decoder = ctc_model('tiny', ROOT / 'weights/tiny/best.pth')
        assert teacher_decoder.character == decoder.character
        teacher.cuda().eval().requires_grad_(False)
        teacher.decoder.fc.register_forward_hook(lambda module, inputs, logits: cache.update(logits=logits.detach()))
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)

    data = OfficialPairs('train', seed=args.seed)
    sampler = GeometryBatchSampler(data.items, args.seed)
    dev = DataLoader(OfficialPairs('dev', seed=args.seed), batch_size=128, num_workers=4,
                     collate_fn=collate, generator=torch.Generator().manual_seed(0))
    assert len(data) == 16522 and len(dev.dataset) == 837 and len(sampler) == 130
    batches = len(sampler)
    fraction = read(CALIBRATION)['selected_fraction']
    peak_lr = cfg['Optimizer']['lr'] * 128 / 1024
    warmup = int(cfg['LRScheduler']['warmup_epoch'] * batches)
    opt, _ = optimizer_for(model, cfg, 30, batches)
    for group in opt.param_groups:
        group['initial_lr'] = peak_lr

    def lr_factor(step):
        if step < warmup:
            return .04 + .96 * step / warmup
        return max(.15, .97 ** ((step - warmup) / batches))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    config = dict(method=args.arm, seed=args.seed, train_samples=len(data), dev_samples=len(dev.dataset),
                  batch_size=128, steps_per_epoch=batches, epochs=None, student_initial_sha256=initial,
                  source_sha256=sha(ROOT / 'reproduction/textzoom/long_dev/train.py'),
                  mr_fraction=fraction, course='LR1-10/MR11-20/HR21+' if args.arm != 'original' else None,
                  dev_metric='Character micro F1 from normalized edit alignment, percent',
                  stop=dict(start_epoch=MONITOR_START, window=WINDOW, plateau_span_pp=PLATEAU_SPAN,
                            decline_pp=DECLINE, consecutive_windows=PATIENCE),
                  lr=dict(warmup_steps=warmup, peak=peak_lr, per_epoch_decay=.97, floor=peak_lr * .15),
                  optimizer=cfg['Optimizer'], loss=cfg['Loss'], exploratory_dev_only=True)
    if (out / 'config.json').exists():
        assert read(out / 'config.json') == config, 'Training configuration differs from saved run'
    else:
        save(out / 'config.json', config)

    history = []
    plateau = dict(plateau_f1=None, decline_epochs=0, median_f1=None)
    epoch_start, step, best = 1, 0, -1.
    event_path = out / 'events.jsonl'
    if (out / 'last.pth').exists():
        state = torch.load(out / 'last.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(state['state_dict'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['random_rng'])
        np.random.set_state(state['numpy_rng'])
        epoch_start, step, best = state['epoch'] + 1, state['step'], state['best_f1']
        history, plateau = state['history'], state['plateau']
        if event_path.exists():
            event_path.write_text(''.join(line + '\n' for line in event_path.read_text().splitlines()
                                          if json.loads(line)['epoch'] < epoch_start))
        if plateau['decline_epochs'] >= PATIENCE:
            save(out / 'completed.json', state['summary'])
            return

    share = 1. if args.arm == 'original' else .5
    with event_path.open('a', buffering=1) as stream:
        def emit(event, **record):
            row = json.dumps(dict(event=event, epoch=epoch, step=step, **record), allow_nan=False)
            stream.write(row + '\n')
            print(row, flush=True)

        for epoch in count(epoch_start):
            begin = time.monotonic()
            model.train()
            data.epoch, sampler.seed = epoch, args.seed + epoch
            loader = DataLoader(data, batch_sampler=sampler, num_workers=4, collate_fn=collate,
                                generator=torch.Generator().manual_seed(sampler.seed))
            rng = torch.Generator(device='cuda').manual_seed(sampler.seed)
            domain = None
            for groups in loader:
                n = sum(len(group['id']) for group in groups)
                tokens = sum(int((group['labels'][3] + group['labels'][6]).sum()) for group in groups)
                opt.zero_grad(set_to_none=True)
                prepared = []
                denominator = 0.
                for group in groups:
                    x = group['lr'].cuda()
                    hr = group['hr'].cuda() if share < 1. else None
                    raw = weights = None
                    if teacher is not None:
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            teacher(hr)
                        raw = cache.pop('logits')
                        weights, _ = reliability(raw, group['word'], decoder.character, 'confidence')
                        denominator += float(weights.sum())
                    prepared.append((group, x, hr, raw, weights))
                coefficient, _ = kd_schedule('e3b' if teacher is not None else 'supervised', step, batches)
                losses = dict(ctc_loss=0., sgm_loss=0., auxiliary_loss=0., kd_loss=0.)
                for group, x, hr, raw, weights in prepared:
                    labels = [value.cuda() for value in group['labels']]
                    pred, sup, ctc, sgm = supervised_loss(model, objective, cfg, x, labels, n, tokens)
                    kd = sup.new_zeros(())
                    if raw is not None:
                        kd = (sequence_kd(pred['ctc_pred'], raw, 4, rng, reduction='none') * weights).sum()
                        kd = kd / max(denominator, 1e-12)
                    loss = share * sup + coefficient * kd
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite main loss')
                    loss.backward()
                    losses['ctc_loss'] += float(ctc.detach())
                    losses['sgm_loss'] += float(sgm.detach())
                    losses['kd_loss'] += float(kd.detach())
                    if hr is not None:
                        aux, _, domain = auxiliary_input(hr, x, min(epoch, 30), fraction, 'reverse',
                                                         group['id'], {}, None)
                        _, aux_loss, _, _ = supervised_loss(model, objective, cfg, aux, labels, n, tokens)
                        if not torch.isfinite(aux_loss):
                            raise FloatingPointError('Nonfinite auxiliary loss')
                        ((1 - share) * aux_loss).backward()
                        losses['auxiliary_loss'] += float(aux_loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                step += 1
                if step == 1 or step % 30 == 0:
                    emit('train', lr=scheduler.get_last_lr()[0], grad_norm=float(norm),
                         auxiliary_domain=domain, kd_coefficient=coefficient, **losses)

            result, rows = evaluate(model, decoder, dev)
            improved = result['f1'] > best
            best = max(best, result['f1'])
            if epoch >= MONITOR_START:
                history.append(result['f1'])
                history = history[-WINDOW:]
                plateau = plateau_step(history, plateau)
            summary = dict(method=args.arm, seed=args.seed, epoch=epoch, step=step, metrics=result,
                           **plateau, best_f1=best, reason='sustained_decline')
            state = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), epoch=epoch, step=step, best_f1=best,
                         history=history, plateau=plateau, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), random_rng=random.getstate(),
                         numpy_rng=np.random.get_state(), summary=summary)
            write_predictions(out / 'last-dev-predictions.jsonl', rows)
            if improved:
                write_predictions(out / 'best-dev-predictions.jsonl', rows)
                tmp = out / 'best.tmp'
                torch.save(dict(state_dict=state['state_dict'], epoch=epoch, metrics=result, config=config), tmp)
                tmp.replace(out / 'best.pth')
            emit('validation', metrics=result, best_f1=best, auxiliary_domain=domain,
                 epoch_seconds=time.monotonic() - begin, **plateau)
            tmp = out / 'last.tmp'
            torch.save(state, tmp)
            tmp.replace(out / 'last.pth')
            if plateau['decline_epochs'] >= PATIENCE:
                save(out / 'completed.json', summary)
                break


if __name__ == '__main__':
    main()
