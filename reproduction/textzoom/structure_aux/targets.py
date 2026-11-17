"""Train-only, bounded translation registration and coarse HR edges.

Sobel targets are not character masks. Correlation screens unreliable pairs;
it does not establish pixel-perfect registration or character correctness.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from reproduction.common import ROOT
from reproduction.textzoom.data import Pairs, image
from reproduction.textzoom.e3_pilot import save, sha

CACHE = ROOT / 'reproduction/results/textzoom/structure-aux/targets'
POLICY = dict(version=1, motion='translation', max_shift_fraction=.12,
              min_correlation=.5, min_retained_area=.65, sobel_sigma=.7)


def gradient(im):
    gray = np.asarray(im.convert('L'), np.float32) / 255.
    gray = cv2.GaussianBlur(gray, (0, 0), .7)
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                         cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def correlation(a, b, valid=None):
    mask = np.ones_like(a, dtype=bool) if valid is None else valid > .99
    x, y = a[mask], b[mask]
    if len(x) < 16 or x.std() < 1e-6 or y.std() < 1e-6:
        return 0.
    return float(np.corrcoef(x, y)[0, 1])


def make_target(lr, hr):
    w, h = lr.size
    # Registration at 2x native LR; edge extraction retains HR detail until pooling.
    size = (2*w, 2*h)
    low = gradient(lr.resize(size, Image.Resampling.BICUBIC))
    high = gradient(hr.resize(size, Image.Resampling.BICUBIC))
    low = cv2.GaussianBlur(low, (0, 0), 1.)
    reg_high = cv2.GaussianBlur(high, (0, 0), 1.)
    matrix = np.eye(2, 3, dtype=np.float32)
    before = correlation(low, reg_high)
    try:
        _, candidate = cv2.findTransformECC(low, reg_high, matrix.copy(), cv2.MOTION_TRANSLATION,
                                            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-4), None, 3)
        if abs(candidate[0, 2]) <= POLICY['max_shift_fraction']*size[0] and abs(candidate[1, 2]) <= POLICY['max_shift_fraction']*size[1]:
            warped = cv2.warpAffine(reg_high, candidate, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            valid = cv2.warpAffine(np.ones_like(high), candidate, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            if correlation(low, warped, valid) > before:
                matrix = candidate
    except cv2.error:
        pass
    aligned = cv2.warpAffine(high, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(np.ones_like(high), matrix, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    after = correlation(low, cv2.warpAffine(reg_high, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), valid)
    scale = float(np.quantile(aligned[valid > .99], .95)) if (valid > .99).any() else 0.
    accepted = bool(after >= POLICY['min_correlation'] and valid.mean() >= POLICY['min_retained_area'] and scale > 1e-6)
    edge = np.clip(aligned / max(scale, 1e-6), 0, 1)
    edge = cv2.resize(edge, (w, h), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(valid, (w, h), interpolation=cv2.INTER_AREA)
    if not accepted:
        valid[:] = 0
    return edge.astype(np.float32), valid.astype(np.float32), dict(accepted=accepted, correlation_before=before,
        correlation_after=after, shift_x=float(matrix[0, 2]/2), shift_y=float(matrix[1, 2]/2), native_size=[w, h])


def target_path(cache, sample_id):
    split, index = sample_id.split('/')
    return Path(cache) / split / (index + '.npz')


def process(item):
    cv2.setNumThreads(1)
    split, row, cache = item
    sample_id = f"{split}/{row['index']:09d}"
    path = target_path(cache, sample_id)
    edge, valid, report = make_target(image(split, row['index'], 'lr'), image(split, row['index'], 'hr'))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, edge=edge.astype(np.float16), valid=valid.astype(np.float16))
    return dict(sample_id=sample_id, target_sha256=sha(path), **report)


def prepare(cache=CACHE, workers=8):
    cache = Path(cache)
    signature = dict(policy=POLICY, source_sha256=sha(Path(__file__)),
                     data_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
    if (cache/'manifest.json').exists():
        manifest = json.loads((cache/'manifest.json').read_text())
        assert manifest['signature'] == signature, 'Target cache version mismatch; use a new cache directory'
        return manifest
    items = Pairs('train').items
    assert len(items) == 16522
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(process, ((s, r, str(cache)) for s, r in items), chunksize=32))
    cache.mkdir(parents=True, exist_ok=True)
    raw = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    (cache/'rows.jsonl').write_text(raw)
    manifest = dict(signature=signature, samples=len(rows), accepted=sum(r['accepted'] for r in rows),
                    rows_sha256=hashlib.sha256(raw.encode()).hexdigest(), train_only=True)
    manifest['accepted_fraction'] = manifest['accepted']/manifest['samples']
    # Deterministic qualitative contact sheet, selected without Dev scores.
    ordered = sorted(rows, key=lambda r:hashlib.sha256(r['sample_id'].encode()).hexdigest())[:32]
    canvas = Image.new('RGB', (512, 32*76), 'white'); draw = ImageDraw.Draw(canvas)
    for k, row in enumerate(ordered):
        split, index = row['sample_id'].split('/'); lr = image(split, int(index), 'lr'); hr = image(split, int(index), 'hr')
        with np.load(target_path(cache, row['sample_id'])) as z:
            edge = Image.fromarray((z['edge'].astype(np.float32)*255).astype(np.uint8))
            valid = Image.fromarray((z['valid'].astype(np.float32)*255).astype(np.uint8))
        for j, im in enumerate((lr, hr, edge, valid)):
            canvas.paste(im.convert('RGB').resize((128, 48)), (128*j, 76*k+20))
        draw.text((2, 76*k), f"{row['sample_id']} corr={row['correlation_after']:.2f} usable={row['accepted']}", fill='black')
    canvas.save(cache/'qualification.png')
    manifest['gate_passed'] = manifest['accepted_fraction'] >= .60
    save(cache/'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--cache', default=str(CACHE)); p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(); print(json.dumps(prepare(a.cache, a.workers), indent=2), flush=True)
