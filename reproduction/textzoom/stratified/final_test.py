"""Score the prelocked selection of all arms once on official Test."""
import argparse
from statistics import mean, stdev

import torch

from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import read, save
from reproduction.textzoom.fused_necks.model import NeckRecognizer
from .split import MANIFEST, TEST, sha
from .train import ARMS, PATIENCE, RUNS, SEEDS, WEIGHTS, FrozenPairs, evaluate, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', action='append', required=True, choices=ARMS, help='All frozen arms to report')
    args = parser.parse_args()
    arms = tuple(arm for arm in ARMS if arm in args.arm)
    if 'original' not in arms or len(arms) < 2:
        parser.error('Include original and at least one confirmed comparison')
    out = RUNS / 'final'
    if (out / 'test-f1.json').exists():
        assert set(read(out / 'test-f1.json')['summary']) == set(arms)
        print(out / 'test-f1.json', flush=True)
        return
    manifest = read(MANIFEST)
    split_sha = sha(MANIFEST)
    frozen = {}
    for arm in arms:
        for seed in SEEDS:
            name = f'{arm}-s{seed}'
            folder = RUNS / name
            complete = read(folder / 'complete.json')
            history = read(folder / 'dev.json')
            assert complete['stopped_epoch'] == len(history) and history[-1]['decline_epochs'] >= PATIENCE
            assert max(history, key=lambda row: row['dev_f1']) == complete['selected']
            assert (complete['method'], complete['seed'], complete['split_sha256']) == (arm, seed, split_sha)
            assert complete['weights_sha256'] == sha(WEIGHTS)
            assert complete['best_sha256'] == sha(folder / 'best.pth')
            frozen[name] = complete
    selection = out / 'locked-selection.json'
    if selection.exists():
        assert read(selection) == frozen, 'The Test selection is already locked'
    else:
        save(selection, frozen)

    predictions = {}
    results = {}
    for arm in arms:
        results[arm] = {}
        for seed in SEEDS:
            name = f'{arm}-s{seed}'
            model, _, decoder, _ = official_components()
            if arm == 'fused':
                model = NeckRecognizer(model, 'safm_lsk', seed)
            model.cuda()
            path = RUNS / name / 'best.pth'
            assert sha(path) == frozen[name]['best_sha256']
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            assert checkpoint['selected'] == frozen[name]['selected']
            assert checkpoint['config']['split_sha256'] == split_sha
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            subsets = {part.rsplit('/', 1)[-1]: evaluate(model, decoder, FrozenPairs(part, seed, manifest))
                       for part in TEST}
            results[arm][str(seed)] = {**{part: f1(rows) for part, rows in subsets.items()},
                                       'overall': f1([row for rows in subsets.values() for row in rows])}
            predictions[name] = subsets
    summary = {arm: {part: dict(mean=mean(per_seed[str(s)][part] for s in SEEDS),
                               sd=stdev(per_seed[str(s)][part] for s in SEEDS))
                     for part in ('easy', 'medium', 'hard', 'overall')}
               for arm, per_seed in results.items()}
    save(out / 'test-predictions.json', predictions)
    save(out / 'test-f1.json', dict(split_sha256=split_sha, selection_sha256=sha(selection),
                                  split='official Test4373, historically observed', metric='character micro F1 (%)',
                                  per_seed=results, summary=summary))


if __name__ == '__main__':
    main()
