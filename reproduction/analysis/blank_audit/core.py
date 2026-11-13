"""CTC blank intervention using exact greedy-path sufficient statistics."""
import numpy as np
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.data import normalize


def transcript(nonblank, margin, b, characters):
    path = np.where(np.asarray(margin) >= b, 0, nonblank)
    return ''.join(characters[int(k)] for t, k in enumerate(path)
                   if k and (t == 0 or k != path[t - 1]))


def fit_offset(cases, characters, target_characters, upper=10.):
    """Scan all greedy-path breakpoints; decoded length need not be monotone."""
    weights = np.array([len(normalize(c)) for c in characters], dtype=int)
    weights[0] = 0
    paths = [np.where(c['margin'] >= 0, 0, c['nonblank']).copy() for c in cases]
    def contribution(path, t):
        if t >= len(path): return 0
        k = path[t]
        return int(weights[k]) if k and (t == 0 or k != path[t - 1]) else 0
    total = sum(sum(contribution(p, t) for t in range(len(p))) for p in paths)
    initial = total
    best = (abs(total - target_characters), 0., total)
    events = sorted((float(v), i, t) for i, c in enumerate(cases)
                    for t, v in enumerate(c['margin']) if 0 <= v < upper)
    index = 0; minimum = maximum = total; states = 1
    while index < len(events):
        value = events[index][0]
        while index < len(events) and events[index][0] == value:
            _, i, t = events[index]; p = paths[i]
            before = contribution(p, t) + contribution(p, t + 1)
            p[t] = cases[i]['nonblank'][t]
            total += contribution(p, t) + contribution(p, t + 1) - before
            index += 1
        b = float(np.nextafter(value, np.inf))
        if b <= upper:
            candidate = (abs(total - target_characters), b, total)
            if candidate[:2] < best[:2]: best = candidate
            minimum = min(minimum, total); maximum = max(maximum, total); states += 1
    verified = sum(len(normalize(transcript(c['nonblank'], c['margin'], best[1], characters))) for c in cases)
    assert verified == best[2]
    return dict(b=best[1], initial_predicted_characters=initial, target_predicted_characters=target_characters,
                calibrated_predicted_characters=verified, absolute_character_gap=best[0],
                exact_match=best[0] == 0, reachable_min=minimum, reachable_max=maximum,
                target_in_reachable_range=minimum <= target_characters <= maximum, states_scanned=states)


def score(sample_id, gt, pred):
    g, p = normalize(gt), normalize(pred)
    ops = Levenshtein.editops(g, p)
    counts = {key: sum(op.tag == tag for op in ops) for key, tag in
              [('deletions', 'delete'), ('substitutions', 'replace'), ('insertions', 'insert')]}
    assert counts['deletions'] - counts['insertions'] == len(g) - len(p)
    return dict(sample_id=sample_id, ground_truth=gt, prediction=pred, correct=g == p,
                edits=len(ops), characters=len(g), predicted_characters=len(p), **counts)


def metrics(rows):
    totals = {k: sum(r[k] for r in rows) for k in
              ['correct', 'edits', 'characters', 'predicted_characters', 'deletions', 'substitutions', 'insertions']}
    return dict(samples=len(rows), **totals, accuracy=100 * totals['correct'] / len(rows),
                cer=100 * totals['edits'] / totals['characters'],
                length_ratio=totals['predicted_characters'] / totals['characters'])
