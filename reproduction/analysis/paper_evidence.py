"""CPU-only paper evidence inventory. Reads history; writes a new audit directory."""
import collections
import csv
import gc
import hashlib
import json
import subprocess
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reproduction/results/paper-evidence-20261114'
OBSERVED = {}


def relative(path): return str(Path(path).relative_to(ROOT))
def local(path): return Path(str(path).replace('/workspace', str(ROOT)))


def sha(path):
    path = Path(path)
    if path not in OBSERVED:
        with path.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
        OBSERVED[path] = dict(sha256=digest, bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    return OBSERVED[path]['sha256']


def read(path):
    sha(path)
    return json.loads(Path(path).read_text())


def save(name, data):
    path = OUT / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def export(name, rows):
    if not rows: return
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def git(*args): return subprocess.check_output(['git', '-c', f'safe.directory={ROOT}', *args], cwd=ROOT)


def source_path(path):
    # APCRD train_transfer/train_attribution explicitly recorded basenames under this directory.
    if '/' not in path: return 'reproduction/textzoom/'+path
    if path.startswith('/'): return relative(local(path))
    return path


def source_versions(configs):
    paths = sorted({source_path(p) for cfg in configs if isinstance(cfg.get('source_sha256'), dict) for p in cfg['source_sha256']})
    commits = git('rev-list', '--reverse', 'main', '--not', 'upstream/main').decode().splitlines()
    commits = [git('rev-parse', 'upstream/main').decode().strip()] + commits
    trees = {}; blobs = set()
    for commit in commits:
        tree = {}
        for row in git('ls-tree', '-r', commit, '--', *paths).decode().splitlines():
            spec, path = row.split('\t', 1); _, kind, oid = spec.split()
            if kind == 'blob': tree[path] = oid; blobs.add(oid)
        trees[commit] = tree
    requested = sorted(blobs)
    raw = subprocess.run(['git','-c',f'safe.directory={ROOT}','cat-file','--batch'],
        cwd=ROOT, input=('\n'.join(requested)+'\n').encode(), capture_output=True, check=True).stdout
    cursor = 0; hashes = {}
    for expected in requested:
        end = raw.index(b'\n', cursor); oid, kind, size = raw[cursor:end].decode().split(); size = int(size)
        assert oid == expected and kind == 'blob'
        value = raw[end+1:end+1+size]; hashes[oid] = hashlib.sha256(value).hexdigest(); cursor = end+size+2
    assert cursor == len(raw)
    treehash = {c:{p:hashes[oid] for p,oid in tree.items()} for c,tree in trees.items()}
    return treehash


def inventory():
    rows = []; all_configs = []
    for path in sorted((ROOT/'reproduction/runs').rglob('config.json')):
        cfg = read(path); donefile = path.parent/'completed.json'
        done = read(donefile) if donefile.exists() else {}
        diagnostic = bool(cfg.get('smoke_steps') or done.get('smoke') or 'diagnostics' in path.parts)
        protocol = 'official-components' if 'official_loss' in cfg else 'geometry-CTC-only' if 'textzoom-geometry' in path.parts else 'legacy-CTC-only'
        if 'textzoom-agrd' in path.parts: protocol = 'legacy-CTC-plus-residual'
        row = dict(folder=relative(path.parent), code=cfg.get('method',cfg.get('name',path.parent.name)), seed=cfg['seed'],
            family=path.relative_to(ROOT/'reproduction/runs').parts[0], diagnostic=diagnostic, completed=bool(done),
            protocol=protocol, epochs=done.get('epochs'), steps=done.get('global_step'),
            source_map=isinstance(cfg.get('source_sha256'),dict), recorded_execution_commit=False)
        rows.append((row,cfg,done,path.parent)); all_configs.append(cfg)
    trees = source_versions(all_configs)
    source_rows = []; checkpoint_rows = []; log_rows = []
    for row,cfg,done,directory in rows:
        sources = cfg.get('source_sha256')
        if isinstance(sources,dict):
            compatible = [c for c,tree in trees.items() if all(tree.get(source_path(p))==digest for p,digest in sources.items())]
            mismatches = []
            for p,digest in sources.items():
                path = ROOT/source_path(p)
                if not path.exists() or sha(path)!=digest: mismatches.append(p)
            row.update(recorded_source_files=len(sources), current_source_matches=not mismatches,
                       source_compatible_commit_count=len(compatible), first_source_compatible_commit=compatible[0] if compatible else None)
            source_rows.append(dict(folder=row['folder'], compatible_commits=compatible, mismatched_current_files=mismatches,
                                    interpretation='These commits reproduce only the recorded source-file set; no runtime Git commit was saved.'))
        else:
            row.update(recorded_source_files=0,current_source_matches=None,source_compatible_commit_count=None,first_source_compatible_commit=None)
        if row['diagnostic']: continue
        events_path = directory/'events.jsonl'
        events = []
        if events_path.exists():
            sha(events_path)
            events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        val = [e for e in events if e.get('event')=='validation']
        row['validation_events'] = len(val)
        train = [e for e in events if e.get('event')=='train']
        epochs = [e for e in events if e.get('event')=='transfer_epoch']
        row['infeasible_target_events'] = sum(len(e.get('infeasible_ids',[])) for e in epochs)
        row['augmentation_fallback'] = sum(e.get('augmentation_fallback',0) for e in epochs)
        log_rows.append(dict(folder=row['folder'], events=len(events), validation_events=len(val),
            selection=cfg.get('selection'), teacher_unchanged=done.get('teacher_unchanged'),student_updated=done.get('student_updated'),
            optimizer_steps=row['steps'], exposures=done.get('exposures'),
            supervised_views=done.get('supervised_views'), source_map=row['source_map'],
            primary_supervised_weight=cfg.get('primary_supervised_weight'),auxiliary_supervised_weight=cfg.get('auxiliary_supervised_weight')))
        for kind in ['last','best']:
            p = directory/(kind+'.pth')
            record = dict(folder=row['folder'],kind=kind,exists=p.exists(),checkpoint_sha256=None,epoch=None,step=None,
                embedded_config_exact=None,event_epoch_agrees=None,earliest_max_word_selection=None)
            if p.exists():
                record['checkpoint_sha256']=sha(p)
                ck = torch.load(p,map_location='cpu',weights_only=False)
                record.update(epoch=ck.get('epoch'),step=ck.get('global_step'),
                              embedded_config_exact=ck.get('config')==cfg)
                if val:
                    chosen = val[-1] if kind=='last' else max(val,key=lambda e:e['metrics']['accuracy'])
                    record['event_epoch_agrees'] = ck.get('epoch')==chosen['epoch'] and ck.get('global_step')==chosen['step']
                    if kind=='best':record['earliest_max_word_selection']=ck.get('epoch')==chosen['epoch']
                del ck; gc.collect()
            checkpoint_rows.append(record)
        print('AUDIT_RUN',row['folder'],flush=True)
    plain = [row for row,_,_,_ in rows]
    export('runs.csv',plain); save('runs.json',plain); save('source-commit-links.json',source_rows)
    export('checkpoints.csv',checkpoint_rows); save('checkpoints.json',checkpoint_rows); export('training-log-inventory.csv',log_rows)
    save('inventory-summary.json',dict(configured_runs=len(rows),formal_runs=sum(not x['diagnostic'] for x in plain),
        diagnostic_runs=sum(x['diagnostic'] for x in plain),
        formal_protocol_counts=dict(collections.Counter(x['protocol'] for x in plain if not x['diagnostic'])),
        no_recorded_execution_commit=True,formal_without_source_map=sum(not x['source_map'] for x in plain if not x['diagnostic']),
        checkpoint_count=len(checkpoint_rows),missing_checkpoints=[r for r in checkpoint_rows if not r['exists']],
        embedded_config_mismatches=[r for r in checkpoint_rows if r['embedded_config_exact'] is False],
        event_checkpoint_disagreements=[r for r in checkpoint_rows if r['event_epoch_agrees'] is False],
        source_mismatches=[r for r in source_rows if r['mismatched_current_files']]))
    return rows


def predictions():
    files = sorted(set((ROOT/'reproduction/runs').rglob('*predictions*.jsonl')) |
                   set((ROOT/'reproduction/results').rglob('*predictions*.jsonl')))
    rows = []; changed = []; parsed = 0
    for p in files:
        if OUT in p.parents: continue
        sha(p); totals = collections.Counter(); ids = set(); invalid = []; labels = set()
        for i,line in enumerate(p.open()):
            if not line.strip():continue
            r=json.loads(line)
            if not all(k in r for k in ['prediction','ground_truth','sample_id']):
                invalid.append(i+1); continue
            pred=''.join(c for c in r['prediction'].lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
            gt=''.join(c for c in r['ground_truth'].lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
            ops=Levenshtein.editops(gt,pred); counts=collections.Counter(o.tag for o in ops)
            values=dict(deletions=counts['delete'],substitutions=counts['replace'],insertions=counts['insert'],
                        edits=len(ops),correct=pred==gt,characters=len(gt),predicted_characters=len(pred))
            assert values['deletions']-values['insertions']==len(gt)-len(pred)
            mismatches={k:dict(stored=r[k],recomputed=v) for k,v in values.items() if k in r and r[k]!=v}
            if mismatches: changed.append(dict(path=relative(p),line=i+1,sample_id=r['sample_id'],mismatches=mismatches))
            totals.update(values); totals['samples']+=1
            if r['sample_id'] in ids:invalid.append(i+1)
            ids.add(r['sample_id']); labels.add(r['sample_id'].split('/')[0])
        parsed+=totals['samples']
        row=dict(path=relative(p),sha256=sha(p),**{k:totals[k] for k in
            ['samples','correct','edits','characters','predicted_characters','deletions','substitutions','insertions']},
            sample_id_prefixes='|'.join(sorted(labels)),invalid_or_duplicate_rows=len(invalid))
        row.update(accuracy=100*totals['correct']/max(1,totals['samples']),cer=100*totals['edits']/max(1,totals['characters']))
        rows.append(row)
    export('prediction-recounts.csv',rows)
    save('prediction-recounts.json',dict(files=len(rows),prediction_rows_recomputed=parsed,mismatches=changed,rows=rows,
        limits=['This count includes repeated Last/Best, historical re-evaluations and calibrated predictions; not independent experiments.',
                'S/D/I use the installed RapidFuzz canonical minimum edit path; decompositions can be nonunique.']))
    return rows


def weights_and_data():
    weights = read(ROOT/'reproduction/results/weight-manifest.json')
    for r in weights:r['actual_sha256']=sha(ROOT/r['path']);r['hash_matches']=r['actual_sha256']==r['sha256']
    save('weight-provenance.json',dict(files=weights,source_script='reproduction/scripts/download_weights.sh',
        labels='Published Tiny/Base checkpoint provenance follows recorded download URLs and matching local SHA256; not a re-download or upstream publication audit.'))
    paths=['reproduction/results/textzoom/selection-audit.json',
        'reproduction/results/textzoom/comprehensive-audit-20261108/data-integrity.json',
        'reproduction/results/textzoom/e3/source-audit-conclusion.json',
        'reproduction/results/textzoom/e3/pretraining-overlap-audit.json',
        'reproduction/results/estr/fixed-20261113/protocol.json',
        'reproduction/results/estr/fixed-20261113/exposure-ledger.json',
        'reproduction/results/estr/base-curriculum-20261113/exposure-ledger.json',
        'reproduction/results/textzoom/explore70-v1/independent-validation-register.json',
        'reproduction/results/blank-audit-20261113/protocol.json']
    evidence={p:dict(sha256=sha(ROOT/p),data=read(ROOT/p)) for p in paths}
    current=read(ROOT/'reproduction/results/textzoom/data-audit.json')
    ids=collections.defaultdict(set);hashes=collections.defaultdict(set)
    for split,items in current['splits'].items():
        for r in items:
            part='test' if split.startswith('test/') else r.get('partition','unknown')
            ids[part].add(f'{split}/{r["index"]:09d}');hashes[part].update(r['pair_hashes'])
    exact={a+'/'+b:len(hashes[a]&hashes[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    estr=read(ROOT/'reproduction/results/estr/fixed-20261113/protocol.json')
    for r in estr['images']:assert sha(ROOT/r['image_path'])==r['sha256']
    register=read(ROOT/'reproduction/results/textzoom/explore70-v1/independent-validation-register.json')
    for r in register['files']:assert sha(ROOT/register['path']/r['name'])==r['sha256']
    save('data-exposure.json',dict(current_partition_counts={k:len(v) for k,v in ids.items()},
        current_encoded_hash_intersections=exact,prior_evidence=evidence,
        estr60_image_and_archive_hashes_verified=True,
        historical_sealed_register_is_not_current_qualification=True,
        conclusion='No current encoded train/dev/test intersection. Prior pixel/MSR audits and limited pretraining snapshot do not rule out shared sources/scenes. Dev/Test/ESTR scores are exposed.'))


def table_evidence(rows):
    targets = [('Aligned-E1','textzoom-aligned'),('Domain-L','textzoom-domain'),('Domain-H','textzoom-domain'),
        ('StageAux-S1','textzoom-staged-aux'),('Order-Reverse','textzoom-order'),('Order-Mixed','textzoom-order'),
        ('End-HMH','textzoom-endpoint'),('KD-Reverse-Base','textzoom-base-curriculum'),('KD-Reverse-Tiny','textzoom-base-curriculum'),
        ('KD-HMH-Base','textzoom-base-curriculum'),('KD-S1-Base','textzoom-base-curriculum'),
        ('Norm-Reverse-Base','textzoom-length-intervention'),('Moment-Reverse-Base','textzoom-moment-kd'),
        ('Consistency-DualLR','textzoom-drop-path')]
    recounted={r['path']:r for r in rows}; tables=[]
    for code,parent in targets:
        selected=[]
        for seed in [42,43,44]:
            path=f'reproduction/runs/{parent}/{code}-seed{seed}/last-dev-predictions.jsonl'
            if path not in recounted:continue
            selected.append(dict(code=code,seed=seed,checkpoint='Last30',dataset='Dev837',source=path,
                **{k:recounted[path][k] for k in ['samples','accuracy','cer','deletions','substitutions','insertions']}))
        if not selected:continue
        tables.extend(selected)
    export('paper-main-dev-per-seed.csv',tables)
    aggregate=[]
    for code,_ in targets:
        selected=[r for r in tables if r['code']==code]
        if not selected:continue
        aggregate.append(dict(code=code,n_seeds=len(selected),protocol='official-components',
            **{key+'_'+label:func(r[key] for r in selected) for key in ['accuracy','cer','deletions','substitutions','insertions']
               for label,func in [('mean',statistics.mean),('std',statistics.stdev)]}))
    export('paper-main-dev-summary.csv',aggregate)
    for source,target in [('reproduction/results/blank-audit-20261113/test-metrics.csv','paper-test-metrics.csv'),
                          ('reproduction/results/blank-audit-20261113/blank-metrics.csv','paper-calibration-metrics.csv')]:
        sha(ROOT/source);(OUT/target).write_bytes((ROOT/source).read_bytes())
    return aggregate


def upstream():
    pin=git('rev-parse','upstream/main').decode().strip()
    changed=git('diff','--name-only','upstream/main','--','openrec','tools','configs').decode().splitlines()
    save('upstream-scope.json',dict(upstream_commit=pin,tracked_official_component_differences=changed,
        limit='Tracked official source parity does not imply identical paired adapter, sampler, fine-tuning data or original pretraining trajectory.'))


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    save('progress.json',dict(status='auditing',no_training=True,no_model_inference=True,started_at=time.time()))
    rows=inventory();recounts=predictions();weights_and_data();table_evidence(recounts);upstream()
    # Byte hashes preserve historical evidence; this audit never writes to its inputs.
    changed=[]
    for path,metadata in OBSERVED.items():
        if path.stat().st_size!=metadata['bytes'] or path.stat().st_mtime_ns!=metadata['mtime_ns']:
            with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=metadata['sha256']:changed.append(relative(path))
    assert not changed,changed
    save('input-manifest.json',{relative(p):m for p,m in OBSERVED.items()})
    save('progress.json',dict(status='complete',no_training=True,no_model_inference=True,
        inputs=len(OBSERVED),historical_inputs_preserved=True,completed_at=time.time()))
    print('PAPER_EVIDENCE_AUDIT_COMPLETE',flush=True)


if __name__=='__main__':main()
