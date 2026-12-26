"""Freeze a single Dev split inside official TextZoom Train."""
from collections import Counter, defaultdict
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from reproduction.textzoom.data import OUT, image, normalize

AUDIT = OUT / 'data-audit.json'
MANIFEST = OUT / 'stratified-20261127' / 'split.json'
TRAIN = ('train1', 'train2')
TEST = ('test/easy', 'test/medium', 'test/hard')
SEED = 42
RATIO = .10
ATTRIBUTES = ('length', 'repeat', 'sticking_proxy', 'clarity_proxy', 'source', 'focal')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sample_id(split, row):
    return f"{split}/{row['index']:09d}"


def image_attributes(lr, length):
    gray = np.asarray(lr.convert('L').resize(
        (min(256, max(4, round(lr.width * 16 / lr.height))), 16),
        Image.Resampling.BILINEAR), dtype=np.float32)
    mid = gray[1:-1, 1:-1]
    lap = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * mid
    clarity = float(np.mean(np.abs(lap)))
    background = np.median(np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1])))
    signal = np.abs(gray - background)
    scale = float(np.percentile(signal, 90))
    if length < 2 or scale < 12 or gray.shape[1] < 2 * length:
        return 'unknown', clarity
    occupancy = (signal >= max(8., .35 * scale)).mean(axis=0)
    active = np.flatnonzero(occupancy >= .15)
    if len(active) < 2:
        return 'unknown', clarity
    gaps = occupancy[active[0]:active[-1] + 1] < .15
    visible = np.count_nonzero(gaps[1:] & ~gaps[:-1])
    return ('few_gaps' if visible * 2 < length - 1 else 'visible_gaps'), clarity


def get_records(audit):
    records = []
    for split in TRAIN + TEST:
        for row in audit['splits'][split]:
            word = normalize(row['word'])
            lr = image(split, row['index'], 'lr')
            sticking, clarity = image_attributes(lr, len(word))
            length = len(word)
            record = dict(id=sample_id(split, row), original_split=split,
                          index=row['index'], eligible=split in TRAIN and row['partition'] != 'excluded',
                          length=('0' if not length else '1-3' if length <= 3 else '4-6' if length <= 6 else
                                  '7-10' if length <= 10 else '11+'),
                          repeat='yes' if any(a == b for a, b in zip(word, word[1:])) else 'no',
                          sticking_proxy=sticking, clarity_score=clarity, source='unknown', focal='unknown',
                          official_difficulty=split.rsplit('/', 1)[-1] if split in TEST else None)
            records.append(record)
    cuts = np.quantile([r['clarity_score'] for r in records if r['eligible']], [1 / 3, 2 / 3]).tolist()
    for record in records:
        record['clarity_proxy'] = ('low', 'middle', 'high')[np.searchsorted(cuts, record['clarity_score'], side='right')]
    return records, cuts


def duplicate_groups(records, audit):
    """Group exact decoded RGB and nearby dHash with the same transcription."""
    parents = list(range(len(records)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parents[max(a, b)] = min(a, b)

    labels = {sample_id(split, row): normalize(row['word']) for split in TRAIN + TEST
              for row in audit['splits'][split]}
    exact, buckets = {}, defaultdict(list)
    for i, rec in enumerate(records):
        for view in ('lr', 'hr'):
            im = image(rec['original_split'], rec['index'], view)
            decoded = im.size, hashlib.sha256(im.tobytes()).digest()
            join(i, exact.setdefault(decoded, i))
            gray = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
            code = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
            label = labels[rec['id']]
            if not label or code in (0, (1 << 64) - 1):
                continue
            candidates = set()
            for band in range(5):
                bucket = buckets[(view, label, band, (code >> (band * 13)) & 8191)]
                candidates.update(bucket)
                bucket.append((i, code))
            for previous, other in candidates:
                if previous != i and (code ^ other).bit_count() <= 4:
                    join(i, previous)
    for i, rec in enumerate(records):
        rec['group'] = records[root(i)]['id']


def distributions(rows):
    return {name: dict(sorted(Counter(row[name] for row in rows).items())) for name in ATTRIBUTES}


def choose_dev(pool, test, n):
    # Match test marginal distributions; jointly balance length with repeat when possible.
    names = [name for name in ATTRIBUTES if name not in ('source', 'focal')]
    keys = [lambda r, field=name: (field, r[field]) for name in names]
    keys.append(lambda r: ('length/repeat', r['length'], r['repeat']))
    pool_counts = Counter(key(r) for r in pool for key in keys)
    test_counts = Counter(key(r) for r in test for key in keys)
    categories = sorted(pool_counts)
    columns = {value: i for i, value in enumerate(categories)}
    targets = np.array([min(pool_counts[k], n * test_counts[k] / len(test)) for k in categories])
    groups = defaultdict(list)
    for rec in pool:
        groups[rec['group']].append(rec)
    order = np.random.default_rng(SEED).permutation(len(groups))
    members = list(groups.values())
    members = [members[i] for i in order]
    counts = np.zeros((len(members), len(columns)), dtype=np.float64)
    sizes = np.array([len(rows) for rows in members])
    for g, rows in enumerate(members):
        for row in rows:
            for key in keys:
                counts[g, columns[key(row)]] += 1
    scale = np.maximum(8., targets)
    selected, levels = set(), np.zeros_like(targets)
    blocked = np.zeros(len(sizes), dtype=bool)
    squared_cost = np.einsum('ij,ij->i', counts, counts / scale)
    seen = 0
    while seen < n:
        fits = ~blocked & (sizes <= n - seen)
        if not fits.any():
            raise RuntimeError('Could not fill the requested Dev count with complete groups')
        gain = np.einsum('ij,j->i', counts, (targets - levels) / scale)
        ranking = np.where(fits, (2 * gain - squared_cost) / sizes, -np.inf)
        index = int(np.argmax(ranking))
        selected.add(members[index][0]['group'])
        levels += counts[index]
        seen += int(sizes[index])
        blocked[index] = True
    return selected


def main():
    if MANIFEST.exists():
        frozen = json.loads(MANIFEST.read_text())
        assert frozen['data_audit_sha256'] == sha(AUDIT)
        print('Frozen manifest:', MANIFEST, sha(MANIFEST), frozen['counts'], flush=True)
        return
    audit = json.loads(AUDIT.read_text())
    rows, cuts = get_records(audit)
    print('Computed attributes for', len(rows), 'samples', flush=True)
    duplicate_groups(rows, audit)
    test = [r for r in rows if r['original_split'] in TEST]
    test_groups = {r['group'] for r in test}
    # Keep the official Test unchanged, dropping train-side overlaps only.
    eligible = [r for r in rows if r['eligible']]
    pool = [r for r in eligible if r['group'] not in test_groups]
    selected = choose_dev(pool, test, round(RATIO * len(pool)))
    train = [r for r in pool if r['group'] not in selected]
    dev = [r for r in pool if r['group'] in selected]
    parts = dict(train=train, dev=dev, test=test)
    groups = [{r['group'] for r in rows} for rows in parts.values()]
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    assert len(train) + len(dev) == len(pool) and len(dev) == round(RATIO * len(pool))
    assert [sum(r['original_split'] == split for r in test) for split in TEST] == [1619, 1411, 1343]
    assert len({r['id'] for r in rows}) == len(rows)
    counts = {name: len(records) for name, records in parts.items()}
    counts['train_excluded_test_overlap'] = len(eligible) - len(pool)
    counts['train_excluded_invalid_label'] = sum(r['original_split'] in TRAIN and not r['eligible'] for r in rows)
    breakdowns = {'official_train': [r for r in rows if r['original_split'] in TRAIN], **parts}
    breakdowns.update({split: [r for r in test if r['original_split'] == split] for split in TEST})
    result = dict(seed=SEED, dev_ratio=RATIO, data_audit_sha256=sha(AUDIT), split_source_sha256=sha(__file__),
                  counts=counts, clarity_cutoffs_from_train=cuts,
                  distributions={name: distributions(recs) for name, recs in breakdowns.items()},
                  attributes=dict(sticking_proxy='LR foreground projection gap deficit, not glyph annotations',
                                  clarity_proxy='Mean absolute grayscale Laplacian at height 16, train terciles',
                                  source='No per-image RealSR/SR-RAW mapping in local LMDBs',
                                  focal='No per-image focal length in local LMDBs',
                                  difficulty='Official Test easy/medium/hard unchanged'),
                  records={name: [{k: r[k] for k in ('id', 'group', 'original_split', *ATTRIBUTES)}
                                  for r in recs] for name, recs in parts.items()},
                  excluded_ids=[r['id'] for r in rows if r['original_split'] in TRAIN
                                and (not r['eligible'] or r['group'] in test_groups)])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create keeps a completed split immutable on subsequent invocations.
    temporary = MANIFEST.parent / '.split.tmp'
    with temporary.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(',', ':'))
        stream.write('\n')
    try:
        MANIFEST.hardlink_to(temporary)
    finally:
        temporary.unlink()
    print(counts, MANIFEST, sha(MANIFEST), flush=True)


if __name__ == '__main__':
    main()
