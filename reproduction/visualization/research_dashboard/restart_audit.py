"""Publish aggregate evidence for the TextZoom restart workspace."""
from collections import Counter
from pathlib import Path
import json

from reproduction.textzoom.stratified.split import AUDIT, MANIFEST, get_records, sha


def main():
    audit = json.loads(AUDIT.read_text())
    manifest = json.loads(MANIFEST.read_text())
    assert manifest['data_audit_sha256'] == sha(AUDIT)
    attributes, _ = get_records(audit)
    indexed = {r['id']: r for r in attributes}
    historical = []
    buckets = Counter()
    for split in ('train1', 'train2'):
        for record in audit['splits'][split]:
            if record['partition'] == 'excluded':
                continue
            digest = int(record['pair_hashes'][0][:8], 16)
            assert (digest % 20 == 0) == (record['partition'] == 'dev')
            if record['partition'] == 'dev':
                historical.append(indexed[f"{split}/{record['index']:09d}"])
                buckets[split] += 1
    assert len(historical) == 837
    dimensions = {name: dict(sorted(Counter(r[name] for r in historical).items()))
                  for name in ('length', 'repeat', 'sticking_proxy', 'clarity_proxy')}
    historical_pairs = AUDIT.parent / 'oof-20261118/historical-pairs.json'
    result = dict(counts=manifest['counts'], split_sha256=sha(MANIFEST), seed=manifest['seed'],
                  old_dev={'counts': buckets, 'distributions': dimensions,
                           'word_accuracy_paired': json.loads(historical_pairs.read_text())},
                  distributions={key: manifest['distributions'][key] for key in ('official_train', 'dev', 'test')})
    target = Path(__file__).parent / 'static/restart-audit.json'
    target.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
