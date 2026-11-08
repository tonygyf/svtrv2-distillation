"""CPU data and experiment-history evidence, without evaluating a recognizer."""
import collections,hashlib,io,json,re,subprocess
from pathlib import Path
import lmdb,numpy as np
from PIL import Image
from reproduction.textzoom.aligned.components import OfficialPairs

def msr_digest(value):
    value=np.asarray(value,dtype=np.float32)
    return hashlib.sha256(str(value.shape).encode()+value.tobytes()).hexdigest()

def scan_data(root,out,read,record,save):
    meta=read(root/'reproduction/results/textzoom/data-audit.json');adapter=OfficialPairs('dev',augment=False)
    indexes={kind:collections.defaultdict(dict) for kind in ['encoded','decoded_rgb','official_MSR']};features={};counts=collections.Counter();sizes=collections.Counter();invalid=collections.defaultdict(list)
    time_map=read(root/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json')['time_steps_by_shape']
    def sharpness(im):
        a=np.asarray(im.convert('L'),dtype=np.float64)
        if min(a.shape)<3:return 0.
        lap=-4*a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
        return float(lap.var())
    for split,items in meta['splits'].items():
        folder=root/'data/TextZoom'/split;record(folder/'data.mdb');env=lmdb.open(str(folder),readonly=True,lock=False,readahead=False)
        with env.begin() as tx:
            assert int(tx.get(b'num-samples'))==len(items)
            for row in items:
                sid=f"{split}/{row['index']:09d}";partition='test' if split.startswith('test/') else row['partition']
                assert tx.get(f"label-{row['index']:09d}".encode()).decode()==row['word']
                raws=[tx.get(f"image_{v}-{row['index']:09d}".encode()) for v in ['hr','lr']]
                assert [hashlib.sha256(v).hexdigest() for v in raws]==row['pair_hashes']
                ims=[Image.open(io.BytesIO(v)).convert('RGB') for v in raws];ratio=max(1,min(12,round(ims[1].width/ims[1].height)))
                sharp=[sharpness(im) for im in ims];shape=None
                for view,raw,im in zip(['hr','lr'],raws,ims):
                    arr=adapter.resizer.resize_norm_img({'image':im},ratio,padding=False)['image'];shape=tuple(arr.shape[-2:])
                    signatures=[hashlib.sha256(raw).hexdigest(),hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest(),msr_digest(arr)]
                    if partition in ['train','dev','test']:
                        for kind,digest in zip(indexes,signatures):indexes[kind][partition].setdefault(digest,[]).append(sid+'/'+view)
                counts[partition]+=1;sizes[shape]+=1
                if partition in ['train','dev']:
                    enc=adapter.encoder({'label':row['word']});n=int(enc['ctc_length']);target=enc['ctc_label'][:n];repeats=int(np.sum(target[1:]==target[:-1]));t=time_map[str(shape)]
                    assert t==shape[1]//4
                    feature=dict(sample_id=sid,source=split,partition=partition,raw_label=row['word'],native_lr_width=ims[1].width,native_lr_height=ims[1].height,msr_shape=list(shape),ctc_steps=t,ctc_target_length=n,ctc_repeats=repeats,ctc_required=n+repeats,ctc_slack=t-n-repeats,hr_laplacian_variance=sharp[0],lr_laplacian_variance=sharp[1],quality_proxy=float(np.log((sharp[1]+1e-6)/(sharp[0]+1e-6))) if sharp[0]>1e-5 else None)
                    features[sid]=feature
                    if n+repeats>t:invalid[partition].append(sid)
        env.close();print('DATA_SCAN',split,len(items),flush=True)
    overlap={}
    for kind,index in indexes.items():
        overlap[kind]={}
        for a,b in [('train','dev'),('train','test'),('dev','test')]:
            shared=index[a].keys()&index[b].keys();overlap[kind][a+'/'+b]=dict(unique_hashes=len(shared),examples=[dict(left=index[a][h][:3],right=index[b][h][:3]) for h in sorted(shared)[:10]])
    cuts=np.quantile([r['quality_proxy'] for r in features.values() if r['partition']=='train' and r['quality_proxy'] is not None],[1/3,2/3]).tolist()
    dev={}
    for key,r in features.items():
        if r['partition']=='dev':
            q=r['quality_proxy'];r['quality_group']='unscorable' if q is None else 'proxy_low' if q<cuts[0] else 'proxy_middle' if q<cuts[1] else 'proxy_high';dev[key]=r
    save(out/'dev-image-features.json',dev)
    prior=read(root/'reproduction/results/textzoom/e3/pretraining-overlap-audit.json')
    assert sum(s['images'] for s in prior['subsets'])==prior['pretraining_images']==3224143
    assert all(not s['invalid_image_examples'] for s in prior['subsets'])
    pretraining=[]
    for s in prior['subsets']:
        detail=read(root/'reproduction/results/textzoom/e3'/(s['subset']+'-overlap-audit.json'));assert detail==s
        p=root/'data/Union14M-L-LMDB-Filtered'/s['subset']/'data.mdb';st=p.stat();env=lmdb.open(str(p.parent),readonly=True,lock=False,readahead=False)
        with env.begin() as tx:assert int(tx.get(b'num-samples'))==s['images']
        env.close();pretraining.append(dict(subset=s['subset'],images=s['images'],file_bytes=st.st_size,mtime_ns=st.st_mtime_ns,matches=s['matches']))
    for name in ['source-review.json','source-audit-conclusion.json','canonical-collision-inspection.json']:read(root/'reproduction/results/textzoom/e3'/name)
    result=dict(counts=dict(counts),exact_overlap=overlap,ctc_infeasible=dict(invalid),quality_proxy=dict(definition='log(nativeLR Laplacian variance/nativeHR Laplacian variance); flatHR unscorable; content/noise/alignment confounded, not official difficulty',cuts_training_only=cuts,dev_counts=dict(collections.Counter(r['quality_group'] for r in dev.values()))),pretraining_prior_audit=dict(total=3224143,prior_matches=prior['matches'],subsets=pretraining,scope='Prior full image scan reused and per-subset records/counts checked; not a new3.2M-image scan. Historical canonical input was fixed128x32, not currentMSR.',limits='No scene-ID mapping or exhaustive near-duplicate audit. Uniform-white collision is not evidence of informative same-scene reuse. Current pretraining MDB contents not all rehashed.'),scene_mapping_available=False,no_model_inference=True)
    save(out/'data-integrity.json',result);return dev,result

def history(root,out,read,record,save):
    runs=[];diagnostics=[];incomplete=[];families=collections.Counter();all_dev_checks=0
    for base in sorted((root/'reproduction/runs').glob('textzoom*')):
        for p in sorted(base.rglob('config.json')):
            if not (p.parent/'completed.json').exists():incomplete.append(str(p.parent.relative_to(root)));continue
            cfg=read(p);done=read(p.parent/'completed.json')
            if done.get('smoke') or 'diagnostics' in p.parts or done.get('global_step',0)<3900:diagnostics.append(str(p.parent.relative_to(root)));continue
            code=cfg.get('method') or done.get('method') or p.parent.name;code=re.sub(r'-seed\d+$','',code)
            code={'E1-lrft':'E1-legacy','E1':'E1-legacy','E2-rawKD':'E2-legacy','E2':'E2-legacy'}.get(code,code)
            evpath=p.parent/'events.jsonl';v=[]
            if evpath.exists():
                record(evpath);events=list(map(json.loads,evpath.read_text().splitlines()));v=[r for r in events if r.get('event')=='validation']
            samples=sorted({r.get('metrics',{}).get('samples') for r in v if r.get('metrics',{}).get('samples') is not None});all_dev_checks+=len(v);families[code]+=1
            runs.append(dict(folder=str(p.parent.relative_to(root)),code=code,seed=cfg.get('seed'),steps=done.get('global_step'),epochs=done.get('epochs'),dev_checks=len(v),dev_samples=samples,last_present=(p.parent/'last.pth').exists(),best_present=(p.parent/'best.pth').exists(),official_components=bool(cfg.get('official_loss')),initial_digest=cfg.get('student_initial_sha256'),data_audit_sha256=cfg.get('data_audit_sha256')))
    tests=[];report_count=0
    for p in sorted((root/'reproduction/results').rglob('*.json')):
        if out in p.parents or p.stat().st_size>3_000_000:continue
        try:d=json.loads(p.read_text())
        except (ValueError,UnicodeDecodeError):continue
        if not isinstance(d,dict) or not isinstance(d.get('rows'),list):continue
        selected=[r for r in d['rows'] if isinstance(r,dict) and r.get('dataset') and ('accuracy' in r or 'correct' in r) and r.get('samples',0)>0]
        for r in selected:
            dataset=str(r['dataset']);is_dev='development' in str(d.get('evaluation_split','')).lower() or '/dev' in dataset.lower()
            if is_dev:continue
            if not any(w in dataset.lower() for w in ['textzoom','common','union','ost','svt','cute','ic1','iiit','artistic','curve','multi_','contextless','salient','general','heavy','weak']):continue
            tests.append(dict(report=str(p.relative_to(root)),dataset=dataset,condition=r.get('condition'),samples=r['samples'],checkpoint=d.get('checkpoint'),checkpoint_kind=d.get('checkpoint_kind'),experiment=d.get('experiment'),is_textzoom='textzoom' in dataset.lower(),report_protocol=d.get('input_protocol'),historical_report=True))
        if selected and any(r['report']==str(p.relative_to(root)) for r in tests):record(p);report_count+=1
    log=subprocess.check_output(['git','-c','safe.directory='+str(root),'log','--reverse','--format=%h%x09%aI%x09%s','--','reproduction/textzoom'],cwd=root,text=True)
    (out/'selection-timeline.tsv').write_text(log)
    result=dict(completed_formal_runs=len(runs),method_labels=len(families),method_counts=dict(families),recorded_validation_checks=all_dev_checks,diagnostic_completed_runs=len(diagnostics),incomplete_config_folders=incomplete,runs=runs,test_report_files=report_count,test_evaluation_rows=len(tests),test_rows=tests,limits='Method-label count is not the number of independent hypotheses. Counts cover extant TextZoom files only; deleted/unlogged trials unknown. Report rows may repeat checkpoints/datasets and are not independent evaluations. Test exposure proves reuse, not direct test-driven checkpoint selection by itself.')
    save(out/'history-inventory.json',result);return result
