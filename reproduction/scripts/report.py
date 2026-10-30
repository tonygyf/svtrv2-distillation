"""Summarize evidence without substituting smoke runs for completed experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'reproduction/results'


def main():
    lines = ['# Experiment status', '', 'Generated from persisted evidence; pending means no completed full-run report.', '',
             '## Official pretrained checkpoint validation', '',
             '| Model | Common mean word accuracy | Pooled CER | Evaluated images |',
             '| --- | ---: | ---: | ---: |']
    for size in ['tiny', 'base']:
        path = RESULTS / f'{size}-official-common.json'
        if not path.exists():
            continue
        rows = json.loads(path.read_text())['rows']
        lines.append(f'| {size} | {100*sum(r["accuracy"] for r in rows)/len(rows):.4f}% | '
                     f'{100*sum(r["character_errors"] for r in rows)/sum(r["characters"] for r in rows):.4f}% | '
                     f'{sum(r["samples"] for r in rows)} |')
    lines += ['', 'These are evaluations of downloaded official weights, not models trained here.', '',
              '## Student experiments', '', '| Method | Stage 1 | Stage 2 | Full evaluation |',
              '| --- | --- | --- | --- |']
    for method in ['none', 'kd', 'rld', 'skd', 'rld_skd']:
        statuses = []
        for stage in [1, 2]:
            folder = ROOT / f'reproduction/runs/full/{method}/stage{stage}'
            if (folder / 'completed.json').exists():
                statuses.append('complete (20 epochs)')
            elif (folder / 'console.log').exists():
                statuses.append('started; inspect console.log')
            else:
                statuses.append('pending')
        path = RESULTS / f'full-{method}.json'
        statuses.append('complete' if path.exists() else 'pending')
        lines.append('| ' + ' | '.join([method] + statuses) + ' |')
    smoke = RESULTS / 'smoke-suite-completed.json'
    lines += ['', f'All five two-stage smoke runs: {"PASS" if smoke.exists() else "pending"}.',
              'Smoke runs use 5 optimizer steps per stage and partial evaluation; no final accuracy claim.', '',
              'User innovation: intentionally unimplemented.', '']
    (RESULTS / 'STATUS.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
