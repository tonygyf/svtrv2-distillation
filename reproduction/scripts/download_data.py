"""Fetch official OpenOCR LMDBs at a pinned dataset revision, verifying SHA256."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
REPO = 'topdu/OpenOCR-Data'

def fetch(item, revision):
    path = ROOT / 'data' / item['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = item.get('lfs', {}).get('oid')
    if not path.exists() or path.stat().st_size != item['size']:
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{item["path"]}'
        chunk_size = 8 * 1024 * 1024
        chunks = path.parent / '.download-chunks'
        chunks.mkdir(exist_ok=True)
        def fetch_chunk(start):
            end = min(start + chunk_size, item['size']) - 1
            part = chunks / str(start)
            if part.exists() and part.stat().st_size == end - start + 1:
                return part
            for attempt in range(15):
                try:
                    # The query key prevents intermediary caches reusing a different Range.
                    response = requests.get(url + f'?download=true&chunk={start}',
                        headers={'Range': f'bytes={start}-{end}'}, timeout=(30, 90))
                    response.raise_for_status()
                    if len(response.content) != end - start + 1:
                        raise ValueError(f'Range length mismatch: {start}, {len(response.content)}')
                    if item['size'] > chunk_size and response.status_code != 206:
                        raise ValueError('Server ignored byte range')
                    part.write_bytes(response.content)
                    return part
                except (requests.RequestException, ValueError):
                    if attempt == 14:
                        raise
                    time.sleep(min(attempt + 1, 5))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            pieces = list(pool.map(fetch_chunk, range(0, item['size'], chunk_size)))
        with open(str(path) + '.part', 'wb') as output:
            for part in pieces:
                output.write(part.read_bytes())
        os.replace(str(path) + '.part', path)
        for part in pieces:
            part.unlink()
        chunks.rmdir()
    digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
    if expected and digest != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    result = {'path': item['path'], 'bytes': path.stat().st_size, 'sha256': digest}
    print(json.dumps(result), flush=True)
    return result

if __name__ == '__main__':
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}', timeout=60)
    response.raise_for_status()
    revision = response.json()['sha']
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}', params={'recursive': 'true', 'limit': 1000}, timeout=60)
    response.raise_for_status()
    files = [x for x in response.json() if x['path'].endswith('/data.mdb') and x['path'].split('/')[0] in {'evaluation', 'u14m', 'OST', 'Union14M-L-LMDB-Filtered'}]
    # Evaluation first so checkpoint validation can run during the training-data download.
    files.sort(key=lambda x: (x['path'].startswith('Union14M'), x['size']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda item: fetch(item, revision), files))
    (ROOT / 'reproduction/results/data-manifest.json').write_text(json.dumps({'repo': REPO, 'revision': revision, 'files': results}, indent=2) + '\n')
