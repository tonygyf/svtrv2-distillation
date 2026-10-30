"""Run the official two-stage SVTRv2 trainer with optional CTC distillation."""
import argparse
import copy
import itertools
import hashlib
import random
import json
import os
from pathlib import Path

import torch
import numpy as np

from reproduction.common import ROOT, config, ctc_model, seed_everything
from reproduction.losses import DistilledLoss
from tools.engine.config import Config
from tools.engine.trainer import Trainer


class ShortLoader:
    """Explicitly labelled smoke runs; full runs use the unmodified loader."""
    def __init__(self, loader, steps):
        self.loader, self.steps = loader, steps
        self.dataset = loader.dataset
        self.batch_sampler = loader.batch_sampler

    def __len__(self):
        return min(self.steps, len(self.loader))

    def __iter__(self):
        return itertools.islice(self.loader, self.steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['none', 'kd', 'rld', 'skd', 'rld_skd'], default='none')
    parser.add_argument('--stage', type=int, choices=[1, 2], default=1)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--pretrained')
    parser.add_argument('--resume')
    parser.add_argument('--smoke-steps', type=int, default=0)
    parser.add_argument('--data-ratio', type=float, default=1.)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = config('tiny', args.stage)
    cfg['Reproduction'] = vars(args)
    cfg['Distillation'] = {'method': args.method, 'teacher': 'weights/base/best.pth',
                           'weight': 1., 'temperature': 4., 'rld_alpha': 1.,
                           'rld_beta': 8., 'rld_alpha_temperature': 1., 'skd_lambda': .1,
                           'skd_variant': 'paper', 'warmup_epochs': 1}
    cfg['Global'].update(epoch_num=args.epochs, seed=args.seed, output_dir=args.output,
                         pretrained_model=args.pretrained, checkpoints=args.resume,
                         cal_metric_during_train=False, grad_clip_val=5.)
    cfg['Global']['save_epoch_step'] = [0, args.epochs]
    cfg['Train']['sampler'].update(first_bs=args.batch_size, fix_bs=True)
    cfg['Train']['loader']['batch_size_per_card'] = args.batch_size
    cfg['Train']['loader']['num_workers'] = 12
    cfg['Train']['dataset']['ratio_list'] = args.data_ratio
    # Linear scaling from the official global batch 1024 on four GPUs.
    cfg['Optimizer']['lr'] = 0.00065 * args.batch_size / 1024
    cfg['Global']['print_batch_step'] = 1 if args.smoke_steps else 20
    if args.smoke_steps:
        cfg['Global'].update(eval_batch_step=[0, 1000000], eval_epoch_step=[1000000, 1])
        cfg['Train']['loader']['num_workers'] = 0
        cfg['LRScheduler']['warmup_epoch'] = min(0.1, args.epochs / 10)
        existing = [p for p in cfg['Train']['dataset']['data_dir_list'] if (Path(p) / 'data.mdb').exists()]
        if not existing:
            raise RuntimeError('Smoke test needs at least one fully downloaded training LMDB')
        cfg['Train']['dataset']['data_dir_list'] = existing
    # Load across the stage-1 / stage-2 decoder namespace boundary explicitly.
    cfg['Global']['pretrained_model'] = None
    Path(args.output).mkdir(parents=True, exist_ok=True)
    import yaml
    filename = Path(args.output) / 'requested.yml'
    filename.write_text(yaml.safe_dump(cfg, sort_keys=False))
    resolved = Config(str(filename))
    # Upstream RatioSampler otherwise reseeds Python/NumPy from OS entropy.
    import tools.engine.trainer as engine
    original_dataloader = engine.build_dataloader
    def seeded_dataloader(config, mode, logger, seed=None, epoch=1, **kwargs):
        effective_seed = args.seed + epoch
        random.seed(effective_seed)
        np.random.seed(effective_seed)
        return original_dataloader(config, mode, logger, seed=effective_seed, epoch=epoch, **kwargs)
    engine.build_dataloader = seeded_dataloader
    # A single visible GPU per process avoids initializing implicit DDP.
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
    trainer = Trainer(resolved, mode='train_eval')
    if args.pretrained and not args.resume:
        payload = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        state = payload.get('state_dict', payload)
        if args.stage == 2 and not any(k.startswith('decoder.ctc_decoder.') for k in state):
            state = {k.replace('decoder.', 'decoder.ctc_decoder.', 1) if k.startswith('decoder.') else k: v
                     for k, v in state.items()}
        missing, unexpected = trainer.model.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith('decoder.gtc_decoder.') for k in missing):
            raise RuntimeError(f'Unexpected pretrained mismatch: missing={missing}, unexpected={unexpected}')
    if args.smoke_steps:
        trainer.train_dataloader = ShortLoader(trainer.train_dataloader, args.smoke_steps)
    def state_hash(model):
        digest = hashlib.sha256()
        for key, value in model.state_dict().items():
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    initial_student_hash = state_hash(trainer.model)
    teacher_before = None
    if args.method != 'none':
        teacher, _, _ = ctc_model('base', ROOT / 'weights/base/best.pth')
        trainer.loss_class = DistilledLoss(trainer.loss_class, teacher.to(trainer.device), args.method,
                                           warmup_steps=0 if args.smoke_steps else len(trainer.train_dataloader))
        trainer.loss_class.steps = trainer.status.get('global_step', 0)
        if args.smoke_steps:
            teacher_before = state_hash(teacher)
    seed_everything(args.seed)
    trainer.train()
    if teacher_before is not None:
        if teacher_before != state_hash(teacher) or any(p.grad is not None for p in teacher.parameters()):
            raise AssertionError('Frozen teacher changed or received gradients')
    checkpoint = Path(args.output) / 'latest.pth'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload['epoch'] != args.epochs:
        raise AssertionError('Training did not reach requested epoch')
    if not all(torch.isfinite(v).all() for v in payload['state_dict'].values()):
        raise AssertionError('Checkpoint contains nonfinite parameters')
    if state_hash(trainer.model) == initial_student_hash and trainer.status.get('epoch', 1) <= args.epochs:
        raise AssertionError('Student parameters never changed')
    (Path(args.output) / 'completed.json').write_text(json.dumps(dict(
        method=args.method, stage=args.stage, epochs=args.epochs, seed=args.seed,
        global_step=payload['global_step'], smoke=bool(args.smoke_steps),
        data_ratio=args.data_ratio, initial_student_sha256=initial_student_hash,
        teacher_unchanged=teacher_before is not None, checkpoint=str(checkpoint),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()), indent=2) + '\n')


if __name__ == '__main__':
    # Official trusted checkpoints contain numpy metadata on recent PyTorch.
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    main()
