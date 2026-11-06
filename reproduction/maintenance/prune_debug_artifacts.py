"""Remove disposable debug outputs only after archiving their textual evidence."""
import hashlib
import json
import tarfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'reproduction/runs'
OUT=ROOT/'reproduction/results/paper-evidence'
REFERENCE_DIRS=[RUN/'textzoom-supervised-schedules/diagnostics/E1-original',RUN/'textzoom-dlrg/diagnostics/E3B-baseline']

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def candidates():
    roots=[]
    for p in RUN.iterdir():
        if not p.is_dir() or p.is_symlink():continue
        if p.name in ['smoke','smoke-filter-check','full-batch-check','batch1024-check','bs256-preflight','diagnostics']:roots.append(p)
        if p.name.startswith('textzoom'):
            roots.extend(q for q in p.iterdir() if q.is_dir() and not q.is_symlink() and (q.name=='diagnostics' or q.name.startswith('smoke')) and q!=RUN/'textzoom-e3/diagnostics')
    selected=[]
    for root in roots:
        for p in root.rglob('*'):
            if p.is_symlink():raise ValueError('Unexpected symlink: '+str(p))
            if not p.is_file():continue
            if p.parent in REFERENCE_DIRS and (p.name=='last.pth' or p.suffix!='.pth'):continue
            assert p.resolve().is_relative_to(RUN.resolve())
            if p.suffix not in ['.pth','.json','.jsonl','.yml','.yaml','.log','.csv','.md','.txt','.py','.sh','.gz']:
                raise ValueError('Unreviewed debug artifact type: '+str(p))
            selected.append(p)
    return sorted(selected)

def main():
    OUT.mkdir(parents=True,exist_ok=True);manifest=OUT/'debug-cleanup-manifest.json'
    if manifest.exists():
        prior=json.loads(manifest.read_text())
        if prior.get('status')=='complete':print('ALREADY_CLEANED',prior['removed_bytes']);return
        raise RuntimeError('Incomplete prior cleanup requires inspection')
    files=candidates();assert files
    records=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p),'action':'delete disposable checkpoint' if p.suffix=='.pth' else 'archive exact text then remove active copy'} for p in files]
    archive=OUT/'diagnostic-text-evidence.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:
            if p.suffix!='.pth':tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    with tarfile.open(archive,'r:gz') as tar:
        members={m.name:m for m in tar.getmembers()}
        for r in records:
            if not r['path'].endswith('.pth'):
                assert r['path'] in members
                assert hashlib.sha256(tar.extractfile(members[r['path']]).read()).hexdigest()==r['sha256']
    formal_before={str(p):sha(p) for p in RUN.rglob('completed.json') if 'diagnostics' not in p.parts and not any(x.startswith('smoke') for x in p.relative_to(RUN).parts) and p.parent not in [RUN/'full-batch-check',RUN/'batch1024-check']}
    data={'status':'archived','created_unix':time.time(),'policy':'Formal runs, configs, logs, predictions, Best/Last/stage checkpoints, original weights and datasets untouched. Only explicitly selected diagnostics/smoke/preflight artifacts removed. Two canonical3-step reference Last checkpoints retained.','archive_sha256':sha(archive),'archive':str(archive.relative_to(ROOT)),'files':records,'formal_completion_hashes_before':formal_before}
    manifest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    for p,r in zip(files,records):
        assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
        p.unlink()
    for p in sorted(RUN.rglob('*'),key=lambda q:len(q.parts),reverse=True):
        if p.is_dir() and not p.is_symlink():
            try:p.rmdir()
            except OSError:pass
    assert all(Path(p).is_file() and sha(Path(p))==h for p,h in formal_before.items())
    data.update(status='complete',removed_files=len(records),removed_bytes=sum(r['bytes'] for r in records),archive_bytes=archive.stat().st_size,formal_completions_unchanged=True,finished_unix=time.time())
    manifest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print('CLEANED',data['removed_files'],'files',data['removed_bytes'],'bytes; archive',data['archive_bytes'],'bytes')

if __name__=='__main__':main()
