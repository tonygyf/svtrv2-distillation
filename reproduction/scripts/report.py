"""Summarize evidence without substituting smoke runs for completed experiments."""
import json
import csv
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
    comparisons = []
    for size in ['tiny', 'base']:
        paths = [RESULTS / f'{size}-official-corruptions.json', RESULTS / f'{size}-official-extended.json']
        if all(p.exists() for p in paths):
            reports = [json.loads(p.read_text()) for p in paths]
            comparisons.append((f'official-{size}', reports))
    for method in ['none', 'kd', 'rld', 'skd', 'rld_skd']:
        path = RESULTS / f'full-{method}.json'
        if path.exists():
            comparisons.append((method, [json.loads(path.read_text())]))
    summary = []
    for name, reports in comparisons:
        rows = [r for report in reports for r in report['rows']]
        efficiency = reports[0]['efficiency']
        for condition in sorted({r['condition'] for r in rows}):
            selected = [r for r in rows if r['condition'] == condition]
            row = {'model': name, 'condition': condition,
                   'parameters': efficiency['parameters'],
                   'latency_batch1_ms': efficiency['measurements'][0]['batch_ms'],
                   'throughput_batch128': efficiency['measurements'][1]['images_per_second']}
            for group, prefix in [('common', 'evaluation/'), ('union14m', 'u14m/'), ('ost', 'OST/')]:
                subset = [r for r in selected if r['dataset'].startswith(prefix)]
                row[group + '_accuracy'] = sum(r['accuracy'] for r in subset) / len(subset) if subset else None
                row[group + '_cer'] = sum(r['character_errors'] for r in subset) / max(1, sum(r['characters'] for r in subset)) if subset else None
            summary.append(row)
    (RESULTS / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    if summary:
        with (RESULTS / 'comparison.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(summary)
        lines += ['## Completed model comparisons', '',
                  'Official rows use pretrained weights; student rows appear only after full training and evaluation.', '',
                  '| Model | Condition | Common word accuracy | Common CER | Union14M accuracy | OST accuracy |',
                  '| --- | --- | ---: | ---: | ---: | ---: |']
        def percent(value):
            return '—' if value is None else f'{100*value:.3f}%'
        for row in summary:
            lines.append('| ' + ' | '.join([row['model'], row['condition']] +
                [percent(row[k]) for k in ['common_accuracy', 'common_cer', 'union14m_accuracy', 'ost_accuracy']]) + ' |')
        lines.append('')
    (RESULTS / 'STATUS.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
