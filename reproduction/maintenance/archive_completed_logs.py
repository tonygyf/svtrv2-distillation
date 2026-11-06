"""Compact finished training stdout; preserve lock files and verify archive bytes."""
import hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/paper-evidence'

def main():
    manifest=OUT/'stdout-archive-manifest.json'
    if manifest.exists():print('ALREADY_ARCHIVED');return
    files=sorted(p for p in (ROOT/'logs').rglob('*') if p.is_file() and p.suffix in ['.log','.out'] and not p.is_symlink())
    records=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    archive=OUT/'completed-stdout.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    with tarfile.open(archive,'r:gz') as tar:
        for r in records:assert hashlib.sha256(tar.extractfile(r['path']).read()).hexdigest()==r['sha256']
    for p,r in zip(files,records):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'];p.unlink()
    manifest.write_text(json.dumps({'status':'complete','files':records,'archived_bytes':sum(r['bytes'] for r in records),'archive_bytes':archive.stat().st_size,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()},ensure_ascii=False,indent=2)+'\n')
    print('ARCHIVED_STDOUT',len(files),sum(r['bytes'] for r in records),'bytes')
if __name__=='__main__':main()
