#!/usr/bin/env python3
"""Phase 1 environment verification for SVTRv2 cross-decoder frozen ablation.

Checks, in one run:
  1. path resolution of the config's relative Union14M paths inside Docker
  2. DataLoader builds and yields one batch (batch_size=2)
  3. model builds and forward() runs
  4. state_dict saves and strict-loads into a fresh model instance
  5. frozen inference under torch.no_grad() produces metrics

Run from the repo root (or anywhere; the script chdirs to the repo root):
    python reproduction/norm_ablation/phase1_verify.py \
        --config configs/rec/parseq/svrtv2_parseq.yml

The test subsamples the LMDBs via Train.dataset.ratio_list so the smoke test
finishes quickly.  That override is for this script only; a real pilot run must
not set ratio_list.
"""
import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

import numpy as np  # noqa: E402
import torch  # noqa: E402

logger = logging.getLogger('phase1')


def tensor_shape(value):
    if hasattr(value, 'shape'):
        return str(tuple(value.shape))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/rec/parseq/svrtv2_parseq.yml')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--ratio-list', type=float, default=0.001,
                    help='per-LMDB subsample ratio for the smoke test only')
    ap.add_argument('--ckpt', default='/tmp/test_ckpt.pth')
    ap.add_argument('--out', default='/tmp/phase1_verify.json')
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    report = {
        'config': args.config,
        'repo': str(REPO),
        'cwd': os.getcwd(),
        'workspace_exists': Path('/workspace').exists(),
        'workspace_is_repo': (Path('/workspace') / 'tools' / 'train_rec.py').exists(),
        'device': args.device,
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count(),
        'cuda_device_name': (torch.cuda.get_device_name(0)
                             if torch.cuda.is_available() else None),
    }
    blockers = []

    # ---------------------------------------------------------------- step 1
    # Config-relative path check.  Configs say ../Union14M-L-LMDB-Filtered
    # and ../evaluation, i.e. relative to the *process cwd* (repo root).
    cfg_rel_train = (REPO / '../Union14M-L-LMDB-Filtered').resolve()
    cfg_rel_eval = (REPO / '../evaluation').resolve()
    data_root = REPO / 'data' / 'Union14M-L-LMDB-Filtered'
    try:
        dirs = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    except FileNotFoundError:
        dirs = []
    report['data_path'] = {
        'config_relative_train': str(REPO / '../Union14M-L-LMDB-Filtered'),
        'config_relative_train_resolved': str(cfg_rel_train),
        'config_relative_train_exists': cfg_rel_train.is_dir(),
        'config_relative_eval_resolved': str(cfg_rel_eval),
        'config_relative_eval_exists': cfg_rel_eval.is_dir(),
        'repo_data_root': str(data_root),
        'repo_data_root_exists': data_root.is_dir(),
        'dirs_in_repo_data_root': dirs,
    }
    if cfg_rel_train.is_dir() and cfg_rel_eval.is_dir():
        data_path_status = 'FIXED_WITH_SYMLINK'
    elif data_root.is_dir():
        data_path_status = 'FOUND'
    else:
        data_path_status = 'FAILED'
        blockers.append('Union14M data not reachable from config or repo/data')
    report['data_path_status'] = data_path_status

    # ---------------------------------------------------------------- config
    from tools.engine.config import Config

    cfg = Config(args.config).cfg
    cfg.setdefault('Global', {})
    cfg['Global']['distributed'] = False
    cfg['Global']['use_amp'] = False
    # Smoke-test overrides only.
    train_ds = cfg['Train']['dataset']
    train_ds['ratio_list'] = [args.ratio_list] * len(train_ds['data_dir_list'])
    cfg['Train']['sampler']['first_bs'] = args.batch_size
    cfg['Train']['sampler']['fix_bs'] = True
    cfg['Train']['loader']['batch_size_per_card'] = args.batch_size
    cfg['Train']['loader']['num_workers'] = 0

    # ---------------------------------------------------------------- step 2
    batch = None
    dataloader_status = 'ERROR'
    dataloader_error = None
    try:
        from tools.data import build_dataloader

        t0 = time.time()
        train_loader = build_dataloader(cfg, 'Train', logger, seed=0,
                                        epoch=1, task='rec')
        report['dataloader_build_seconds'] = round(time.time() - t0, 3)
        report['dataloader_len_batches'] = len(train_loader)
        t0 = time.time()
        for idx, candidate in enumerate(train_loader):
            batch = candidate
            if int(candidate[0].shape[0]) >= 2 or idx >= 20:
                break
        report['dataloader_first_batch_seconds'] = round(time.time() - t0, 3)
        if batch is None:
            raise RuntimeError('DataLoader yielded no batch')
        dataloader_status = 'OK'
    except Exception as exc:  # noqa: BLE001
        dataloader_error = f'{type(exc).__name__}: {exc}'
        report['dataloader_traceback'] = traceback.format_exc()
        blockers.append(f'dataloader: {dataloader_error}')
        logger.error('dataloader failed: %s', dataloader_error)

    if batch is not None:
        images, labels, lengths = batch[0], batch[1], batch[2]
        report['dataloader_sample'] = {
            'batch_shape': list(images.shape),
            'image_shape': list(images.shape[1:]),
            'label_tensor_shape': list(labels.shape),
            'max_text_length': int(lengths.max().item()),
            'batch_size': int(images.shape[0]),
            'dtype': str(images.dtype),
        }
    else:
        # Fall back to a synthetic batch so steps 3-5 can still be checked.
        images = torch.randint(0, 255, (args.batch_size, 3, 32, 128),
                               dtype=torch.uint8).float() / 255.0
        images = (images - 0.5) / 0.5
        labels = torch.randint(0, 40, (args.batch_size, 27), dtype=torch.long)
        lengths = torch.full((args.batch_size,), 5, dtype=torch.long)
        batch = [images, labels, lengths]
        report['dataloader_sample'] = {
            'fallback_synthetic': True,
            'batch_shape': list(images.shape),
            'image_shape': list(images.shape[1:]),
            'label_tensor_shape': list(labels.shape),
            'max_text_length': int(lengths.max().item()),
            'batch_size': int(images.shape[0]),
        }
    report['dataloader_status'] = dataloader_status

    # ---------------------------------------------------------------- model
    from openrec.modeling import build_model
    from openrec.postprocess import build_post_process

    post_process = build_post_process(cfg['PostProcess'], cfg['Global'])
    char_num = post_process.get_character_num()
    cfg['Architecture']['Decoder']['out_channels'] = char_num
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg['Architecture']).to(device)
    model.eval()
    report['model'] = {
        'algorithm': cfg['Architecture'].get('algorithm'),
        'encoder': cfg['Architecture']['Encoder'].get('name'),
        'decoder': cfg['Architecture']['Decoder'].get('name'),
        'out_channels': int(char_num),
        'params': int(sum(p.numel() for p in model.parameters())),
        'device': str(device),
    }

    # ---------------------------------------------------------------- step 3
    forward_status = 'ERROR'
    try:
        images_d = images.to(device)
        t0 = time.time()
        with torch.enable_grad():
            output = model(images_d)
        report['forward_seconds'] = round(time.time() - t0, 3)
        report['forward_output_shape'] = str(tuple(output.shape))
        report['forward_output_requires_grad'] = bool(output.requires_grad)
        report['forward_output_finite'] = bool(torch.isfinite(output).all())
        forward_status = 'OK'
    except Exception as exc:  # noqa: BLE001
        report['forward_output_shape'] = None
        report['forward_traceback'] = traceback.format_exc()
        blockers.append(f'forward: {type(exc).__name__}: {exc}')
        logger.error('forward failed: %s', exc)
    report['forward_status'] = forward_status

    # ------------------------------------------------------- step 3b (train)
    # One real training-mode forward + backward, as required for "single batch
    # forward/backward" before launching any 20-epoch pilot.
    train_step = {'status': 'ERROR'}
    try:
        from openrec.losses import build_loss

        model.train()
        loss_class = build_loss(cfg['Loss'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        optimizer.zero_grad(set_to_none=True)
        batch_dev = [images.to(device), labels.to(device), lengths.to(device)]
        t0 = time.time()
        preds_train = model(batch_dev[0], data=batch_dev[1:])
        loss_dict = loss_class(preds_train, batch_dev)
        loss_value = float(loss_dict['loss'].detach().cpu())
        loss_dict['loss'].backward()
        grad_params = sum(1 for p in model.parameters()
                          if p.grad is not None and torch.isfinite(p.grad).all()
                          and float(p.grad.abs().sum()) > 0)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1e9))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        train_step = {
            'status': 'OK',
            'seconds': round(time.time() - t0, 3),
            'loss': loss_value,
            'loss_finite': bool(np.isfinite(loss_value)),
            'params_with_nonzero_grad': grad_params,
            'total_params': int(sum(p.numel() for p in model.parameters())),
            'grad_norm': grad_norm,
        }
    except Exception as exc:  # noqa: BLE001
        train_step['traceback'] = traceback.format_exc()
        blockers.append(f'train step: {type(exc).__name__}: {exc}')
        logger.error('train step failed: %s', exc)
    model.eval()
    report['train_step'] = train_step

    # ---------------------------------------------------------------- step 4
    checkpoint_save_status = 'ERROR'
    checkpoint_load_status = 'ERROR'
    checkpoint_detail = {}
    ckpt_dir = os.path.dirname(args.ckpt)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    try:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({'state_dict': state,
                    'metrics': {'acc': 0.0},
                    'epoch': 0,
                    'note': 'phase1 save/load roundtrip'}, args.ckpt)
        checkpoint_save_status = 'OK'
        checkpoint_detail['path'] = args.ckpt
        checkpoint_detail['size_mb'] = round(os.path.getsize(args.ckpt) / 1024**2, 2)
        checkpoint_detail['num_tensors'] = len(state)
    except Exception as exc:  # noqa: BLE001
        checkpoint_detail['save_error'] = f'{type(exc).__name__}: {exc}'
        blockers.append(f'checkpoint save: {checkpoint_detail["save_error"]}')

    if checkpoint_save_status == 'OK':
        try:
            payload = torch.load(args.ckpt, map_location='cpu',
                                 weights_only=False)
            loaded = payload['state_dict'] if 'state_dict' in payload else payload
            model2 = build_model(cfg['Architecture']).to(device)
            model2.eval()
            result = model2.load_state_dict(loaded, strict=True)
            own = model2.state_dict()
            key_match = sorted(own) == sorted(loaded)
            shape_match = all(own[k].shape == loaded[k].shape
                              for k in own if k in loaded)
            diffs = [float((own[k].detach().cpu() - loaded[k]).abs().max())
                     for k in own if k in loaded and own[k].shape == loaded[k].shape]
            max_diff = max(diffs) if diffs else None
            checkpoint_detail.update({
                'missing_keys': list(result.missing_keys),
                'unexpected_keys': list(result.unexpected_keys),
                'all_keys_match': bool(key_match),
                'all_shapes_match': bool(shape_match),
                'max_abs_diff_after_load': max_diff,
            })
            if key_match and shape_match and not result.missing_keys \
                    and not result.unexpected_keys and (max_diff or 0.0) == 0.0:
                checkpoint_load_status = 'STRICT_OK'
            else:
                checkpoint_load_status = 'MISMATCH'
                blockers.append('checkpoint strict load mismatch')
        except Exception as exc:  # noqa: BLE001
            checkpoint_load_status = 'MISMATCH'
            checkpoint_detail['load_error'] = f'{type(exc).__name__}: {exc}'
            checkpoint_detail['load_traceback'] = traceback.format_exc()
            blockers.append(f'checkpoint load: {checkpoint_detail["load_error"]}')
            model2 = model
    else:
        model2 = model
    report['checkpoint_save_status'] = checkpoint_save_status
    report['checkpoint_load_status'] = checkpoint_load_status
    report['checkpoint_detail'] = checkpoint_detail

    # ---------------------------------------------------------------- step 5
    frozen_inference_status = 'ERROR'
    inference = {}
    try:
        model2.eval()
        with torch.no_grad():
            t0 = time.time()
            preds = model2(images_d)
            inference['seconds'] = round(time.time() - t0, 3)
            batch_np = [t.detach().cpu().numpy() for t in batch]
            post_result = post_process(preds.detach().cpu(), batch_np)
            from openrec.metrics import build_metric
            metric = build_metric(cfg['Metric'])
            metric(post_result, batch_np)
            values = metric.get_metric()
        inference['output_shape'] = str(tuple(preds.shape))
        inference['requires_grad'] = bool(preds.requires_grad)
        inference['params_with_grad'] = int(
            sum(1 for p in model2.parameters() if p.grad is not None))
        backprop_blocked = False
        backprop_error = None
        try:
            preds.float().sum().backward()
        except RuntimeError as exc:
            backprop_blocked = True
            backprop_error = str(exc)
        inference['backprop_blocked'] = backprop_blocked
        inference['backprop_error'] = backprop_error
        inference['metrics'] = values
        inference['decoded_text_sample'] = list(post_result[0])[:4]
        inference['decoded_label_sample'] = list(post_result[1])[:4]
        frozen_inference_status = 'OK'
    except Exception as exc:  # noqa: BLE001
        inference['traceback'] = traceback.format_exc()
        blockers.append(f'frozen inference: {type(exc).__name__}: {exc}')
        logger.error('frozen inference failed: %s', exc)
    report['frozen_inference_status'] = frozen_inference_status
    report['frozen_inference_metrics'] = inference

    # ---------------------------------------------------------------- output
    if not blockers:
        conclusion = 'READY_FOR_PILOT'
    else:
        conclusion = 'BLOCKERS: ' + '; '.join(blockers)
    report['conclusion'] = conclusion
    report['blockers'] = blockers

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0 if not blockers else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(json.dumps({'dataloader_status': 'ERROR',
                          'forward_status': 'ERROR',
                          'conclusion': 'BLOCKERS: unhandled exception',
                          'blockers': [traceback.format_exc()]}, indent=2))
        sys.exit(2)
