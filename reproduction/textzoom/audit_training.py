"""Read-only E1/E2 evidence audit and a small real-batch gradient replay."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from reproduction.common import ROOT, ctc_model, seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import ctc, digest, encode, sequence_kd, validate

OUT = ROOT / 'reproduction/results/textzoom'

def local(path):
    return ROOT / str(path).removeprefix('/workspace/')

def read(path):
    return json.loads(Path(path).read_text())

def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def norm(grads):
    return math.sqrt(sum(float(g.detach().double().square().sum()) for g in grads if g is not None))

def check_run(entry, initial):
    folder = local(entry['folder'])
    cfg, done = read(folder / 'config.json'), read(folder / 'completed.json')
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    training = [e for e in events if e['event'] == 'train']
    validation = [e for e in events if e['event'] == 'validation']
    assert [e['step'] for e in training] == list(range(10, 3901, 10))
    assert [e['epoch'] for e in validation] == list(range(1, 31))
    assert all(e['step'] == e['epoch'] * 130 and e['metrics']['samples'] == 837 for e in validation)
    assert cfg['train_samples'] == 16522 and cfg['dev_samples'] == 837
    assert cfg['epochs'] == 30 and cfg['batch_size'] == 128 and cfg['lr'] == 1e-4
    assert done['global_step'] == 3900 and not done['smoke']
    assert cfg['seed'] == entry['seed'] and cfg['student_initial_sha256'] == digest(initial)
    teacher_used = cfg['teacher'] is not None
    assert teacher_used == (entry['family'] == 'E2')
    if teacher_used:
        assert done['teacher_unchanged'] and cfg['teacher_state_sha256'] == digest(initial)
    loss_residual = max(abs(e['loss'] - e['ctc_loss'] - min(1, e['step'] / 130) * cfg['kd_weight'] * e['kd_loss']) for e in training)
    lr_residual = max(abs(e['lr'] - cfg['lr'] * (1 + math.cos(math.pi * e['step'] / 3900)) / 2) for e in training)
    assert loss_residual < 2e-6 and lr_residual < 1e-14
    assert all(math.isfinite(e[k]) for e in training for k in ['loss', 'ctc_loss', 'kd_loss', 'lr', 'grad_norm'])
    assert all(e['kd_loss'] > 0 for e in training) if teacher_used else all(e['kd_loss'] == 0 for e in training)
    earliest = max(validation, key=lambda e: e['metrics']['accuracy'])
    checkpoints = {}
    for kind in ['best', 'last']:
        path = folder / (kind + '.pth')
        state = torch.load(path, map_location='cpu', weights_only=False)
        report = read(local(entry['reports'][kind]))
        assert file_hash(path) == report['checkpoint_sha256']
        expected_epoch = earliest['epoch'] if kind == 'best' else 30
        assert state['epoch'] == expected_epoch and state['global_step'] == expected_epoch * 130
        assert state['best_dev_accuracy'] == earliest['metrics']['accuracy']
        step_counts = {int(v['step']) for v in state['optimizer']['state'].values()}
        assert step_counts == {state['global_step']}
        assert len(state['optimizer']['state']) == len(list(initial.parameters()))
        changed = 0
        diff2 = initial2 = 0.
        by_group = {}
        for name, parameter in initial.named_parameters():
            final = state['state_dict'][name]
            assert torch.isfinite(final).all()
            delta = (final.double() - parameter.detach().double())
            count = int(torch.count_nonzero(delta))
            changed += count
            diff2 += float(delta.square().sum())
            initial2 += float(parameter.detach().double().square().sum())
            group = name.split('.')[0]
            by_group[group] = by_group.get(group, 0) + count
        assert changed > 0 and all(v > 0 for v in by_group.values())
        assert state['scheduler']['last_epoch'] == state['global_step']
        if kind == 'last':
            assert state['optimizer']['param_groups'][0]['lr'] == 0
        checkpoints[kind] = {'epoch': state['epoch'], 'step': state['global_step'], 'sha256': report['checkpoint_sha256'], 'optimizer_parameter_tensors': len(state['optimizer']['state']), 'optimizer_steps': sorted(step_counts), 'changed_parameter_elements': changed, 'changed_by_component': by_group, 'relative_parameter_l2_change': math.sqrt(diff2 / initial2)}
    blocks = {}
    for label, subset in [('first_5_epochs', training[:65]), ('last_5_epochs', training[-65:])]:
        # These are every-10-step snapshots, not exact sample-weighted epoch means.
        blocks[label] = {key: statistics.mean(e[key] for e in subset) for key in ['ctc_loss', 'kd_loss', 'grad_norm']}
    return {'family': entry['family'], 'seed': entry['seed'], 'folder': str(folder.relative_to(ROOT)), 'config': cfg, 'epochs': 30, 'steps': 3900, 'batches_per_epoch': 130, 'last_batch_samples': 10, 'total_training_sample_visits': 16522 * 30, 'training_snapshots': len(training), 'validation_checks': len(validation), 'training_seconds_including_dev': sum(e['epoch_seconds'] for e in validation), 'loss_identity_max_abs_error': loss_residual, 'cosine_lr_max_abs_error': lr_residual, 'kd_positive_snapshots': sum(e['kd_loss'] > 0 for e in training), 'gradient_norm_positive_snapshots': sum(e['grad_norm'] > 0 for e in training), 'gradient_clip_preclip_exceedances': sum(e['grad_norm'] > 5 for e in training), 'checkpoint_evidence': checkpoints, 'sampled_loss_blocks': blocks, 'best_dev_epoch': earliest['epoch'], 'best_dev_accuracy': earliest['metrics']['accuracy'], 'last_dev_accuracy': validation[-1]['metrics']['accuracy'], 'dev_last10_range': [min(e['metrics']['accuracy'] for e in validation[-10:]), max(e['metrics']['accuracy'] for e in validation[-10:])], 'validation_history': [{'epoch': e['epoch'], 'accuracy': e['metrics']['accuracy']} for e in validation]}

def gradient_replay():
    """No saved checkpoint is changed; gradients are from the current training path."""
    seed_everything(42)
    batch = next(iter(DataLoader(Pairs('train'), batch_size=16, shuffle=False, num_workers=0)))
    teacher, _, decode = ctc_model('tiny', ROOT / 'weights/tiny/best.pth')
    teacher = teacher.cuda().eval().requires_grad_(False)
    before = digest(teacher)
    cache = {}
    handle = teacher.decoder.fc.register_forward_hook(lambda m, i, o: cache.update(logits=o.detach()))
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        teacher(batch['hr'].cuda())
    teacher_logits = cache.pop('logits')
    labels, lengths = encode(batch['train_label'], decode.character, 'cuda')
    results = []
    for checkpoint in ['weights/tiny/best.pth', 'reproduction/runs/textzoom/E2-rawKD/last.pth']:
        student, _, _ = ctc_model('tiny', ROOT / checkpoint)
        student = student.cuda().train()
        params = list(student.parameters())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = student(batch['lr'].cuda())
        supervised = ctc(logits, labels, lengths).mean()
        kd = sequence_kd(logits, teacher_logits, 4, torch.Generator(device='cuda').manual_seed(43))
        ctc_grads = torch.autograd.grad(supervised, params, retain_graph=True, allow_unused=True)
        kd_grads = torch.autograd.grad(kd, params, retain_graph=True, allow_unused=True)
        ctc_norm, kd_norm = norm(ctc_grads), norm(kd_grads)
        assert ctc_norm > 0 and kd_norm > 0 and math.isfinite(kd_norm)
        assert all(torch.isfinite(g).all() for g in kd_grads if g is not None)
        assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
        dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(ctc_grads, kd_grads) if a is not None and b is not None)
        components = {}
        for (name, _), grad in zip(student.named_parameters(), kd_grads):
            group = name.split('.')[0]
            components[group] = components.get(group, 0.) + (float(grad.double().square().sum()) if grad is not None else 0.)
        components = {k: math.sqrt(v) for k, v in components.items()}
        assert all(v > 0 for v in components.values())
        del ctc_grads, kd_grads
        saved = student.decoder.fc.weight.detach().clone()
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=.05)
        (supervised + kd).backward()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        optimizer.step()
        update = float((student.decoder.fc.weight.detach() - saved).abs().max())
        assert update > 0
        results.append({'starting_checkpoint': checkpoint, 'batch_samples': 16, 'teacher_input': 'HR', 'student_input': 'LR', 'student_output_shape': list(logits.shape), 'teacher_output_shape': list(teacher_logits.shape), 'ctc_loss': float(supervised.detach()), 'kd_loss': float(kd.detach()), 'ctc_parameter_gradient_l2': ctc_norm, 'kd_parameter_gradient_l2': kd_norm, 'kd_gradient_by_component_l2': components, 'ctc_kd_gradient_cosine': dot / (ctc_norm * kd_norm), 'probe_lr': 1e-4, 'classifier_max_abs_update_in_memory': update, 'scope': 'independent 16-image replay, not a recording of historical per-step gradients'})
        del student, optimizer, logits, supervised, kd, params
    handle.remove()
    assert digest(teacher) == before
    return {'teacher_state_unchanged': True, 'teacher_requires_grad_false': True, 'teacher_gradients_none': True, 'sample_ids': batch['id'], 'replays': results, 'saved_checkpoints_modified': False}

def seed_summary(entries):
    values = []
    for entry in entries:
        for kind in ['last', 'best']:
            rows = [r for r in read(local(entry['reports'][kind]))['rows'] if r['condition'] == 'lr']
            assert sum(r['samples'] for r in rows) == 4373
            values.append({'family': entry['family'], 'seed': entry['seed'], 'checkpoint_kind': kind, 'word_accuracy_percent': 100 * sum(r['correct'] for r in rows) / 4373, 'cer_percent': 100 * sum(r['character_errors'] for r in rows) / sum(r['characters'] for r in rows)})
    summaries = []
    paired = []
    for kind in ['last', 'best']:
        for family in ['E1', 'E2']:
            subset = [r for r in values if r['family'] == family and r['checkpoint_kind'] == kind]
            assert sorted(r['seed'] for r in subset) == [42, 43, 44]
            summaries.append({'family': family, 'checkpoint_kind': kind, **{key + suffix: f([r[key] for r in subset]) for key in ['word_accuracy_percent', 'cer_percent'] for suffix, f in [('_mean', statistics.mean), ('_sample_std', statistics.stdev)]}})
        for seed in [42, 43, 44]:
            a = next(r for r in values if r['seed'] == seed and r['family'] == 'E1' and r['checkpoint_kind'] == kind)
            b = next(r for r in values if r['seed'] == seed and r['family'] == 'E2' and r['checkpoint_kind'] == kind)
            paired.append({'checkpoint_kind': kind, 'seed': seed, 'word_accuracy_change_pp': b['word_accuracy_percent'] - a['word_accuracy_percent'], 'cer_change_pp': b['cer_percent'] - a['cer_percent']})
    with (OUT / 'followup/three-seed-metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(values)
    return {'primary_checkpoint': 'last, fixed 30-epoch budget', 'secondary_checkpoint': 'best, earliest validation word-accuracy maximum', 'summary_type': 'multi_seed', 'seeds': [42, 43, 44], 'individual': values, 'summary': summaries, 'paired_E2_minus_E1': paired, 'interpretation': 'n=3; describe seed consistency, not proof of significance or hyperparameter optimality'}

def main():
    entries = read(OUT / 'followup/repeat-completed.json')['experiments']
    initial, _, _ = ctc_model('tiny', ROOT / 'weights/tiny/best.pth')
    runs = [check_run(entry, initial) for entry in entries]
    loader = DataLoader(Pairs('dev'), batch_size=128, num_workers=4, shuffle=False)
    for entry, run in zip(entries, runs):
        model, _, decode = ctc_model('tiny', local(entry['folder']) / 'best.pth')
        metric = validate(model.cuda(), decode, loader, 'lr')
        assert metric['accuracy'] == run['best_dev_accuracy'] and metric['samples'] == 837
        run['independent_best_dev_recheck'] = metric
        del model
    meta = read(OUT / 'data-audit.json')
    hashes = {k: set() for k in ['train', 'dev', 'test']}
    invalid = []
    max_required = 0
    labels_filtered = 0
    for split, rows in meta['splits'].items():
        for row in rows:
            partition = 'test' if split.startswith('test/') else row['partition']
            if partition not in hashes:
                continue
            hashes[partition].update(row['pair_hashes'])
            if partition in ['train', 'dev']:
                word = row['train_label']
                required = len(word) + sum(a == b for a, b in zip(word, word[1:]))
                max_required = max(max_required, required)
                if required > 32:
                    invalid.append({'split': split, 'index': row['index'], 'word': word, 'required_steps': required})
                labels_filtered += row['word'] != word
    overlap = {a + '-' + b: len(hashes[a] & hashes[b]) for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]}
    assert not any(overlap.values()) and not invalid
    result = {'status': 'passed', 'scope': 'six fixed-budget E1/E2 runs; current-path gradient replay; source, logs and optimizer/checkpoint consistency', 'source_sha256': {str(p): file_hash(ROOT / p) for p in ['reproduction/textzoom/train.py', 'reproduction/textzoom/data.py']}, 'data': {'train_pairs': 16522, 'dev_pairs': 837, 'test_pairs': 4373, 'excluded_pairs': meta['excluded'], 'exact_encoded_image_hash_intersections': overlap, 'max_ctc_required_steps_train_dev': max_required, 'network_ctc_steps': 32, 'infeasible_gt_targets': invalid, 'labels_changed_by_dictionary_filter': labels_filtered}, 'runs': runs, 'gradient_replay': gradient_replay(), 'limitations': ['Training logs store every tenth step, not every batch or per-loss historical gradients.', 'Current replay verifies autograd connectivity but cannot retrospectively measure every historical KD gradient.', 'A validation plateau supports the stated fine-tuning budget; it does not prove globally optimal training.', 'Hash checks cover exact images, not scene-level or semantic near duplicates; official pretrained-data overlap is not independently audited.']}
    pixel_path = OUT / 'pixel-overlap-audit.json'
    if pixel_path.exists():
        pixels = read(pixel_path)
        assert all(r['unique_image_hashes'] == 0 for kind in pixels['overlap'].values() for r in kind.values())
        result['data']['decoded_and_network_input_pixel_audit'] = pixels
    (OUT / 'training-audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    summary = seed_summary(entries)
    (OUT / 'followup/three-seed-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'runs': len(runs), 'data': result['data'], 'gradient_replay': result['gradient_replay'], 'three_seed': summary['summary']}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
