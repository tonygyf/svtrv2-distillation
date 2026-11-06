"""Paired image and crossed seed/image bootstrap; CPU only, fixed Last reports."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
from rapidfuzz.distance import Levenshtein

ROOT=Path(__file__).resolve().parents[2]

def local(path):return Path(str(path).replace('/workspace',str(ROOT)))
def read(path):return json.loads(local(path).read_text())
def save(path,data):
    path=local(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def normalize(text):return ''.join(c for c in text.lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
def load_cases(report):
    path=local(report);meta=read(path);cases={}
    for pred in path.parent.glob(meta['predictions_glob']):
        for line in pred.open():
            row=json.loads(line);assert row['view']=='lr'
            key=row['sample_id'];assert key not in cases
            gt,p=normalize(row['ground_truth']),normalize(row['prediction'])
            cases[key]=(gt,Levenshtein.distance(gt,p),int(gt==p))
    assert len(cases)==837
    row=meta['rows'][0]
    assert sum(x[1] for x in cases.values())==row['character_errors']
    assert sum(x[2] for x in cases.values())==row['correct']
    return cases

def paired_arrays(candidate_reports,baseline_reports):
    assert len(candidate_reports)==len(baseline_reports)>0
    cer=[];word=[];identifiers=None;lengths=None
    for a,b in zip(candidate_reports,baseline_reports):
        ma,mb=read(a),read(b);assert ma['seed']==mb['seed'] and ma['checkpoint_kind']==mb['checkpoint_kind']=='last'
        ca,cb=load_cases(a),load_cases(b);keys=sorted(ca);assert set(ca)==set(cb)
        if identifiers is None:identifiers=keys;lengths=np.array([len(ca[k][0]) for k in keys])
        assert keys==identifiers
        assert all(ca[k][0]==cb[k][0] for k in keys)
        assert all(len(ca[k][0])==lengths[i] for i,k in enumerate(keys))
        cer.append([cb[k][1]-ca[k][1] for k in keys]);word.append([ca[k][2]-cb[k][2] for k in keys])
    return np.asarray(cer,dtype=float),np.asarray(word,dtype=float),lengths

def intervals(edits,words,lengths,resamples=10000,seed=20261105):
    """Positive means candidate improvement; CER uses pooled character denominator."""
    edits,words,lengths=np.asarray(edits),np.asarray(words),np.asarray(lengths)
    assert edits.shape==words.shape and edits.ndim==2 and edits.shape[1]==len(lengths)
    s,n=edits.shape;assert np.all(lengths>=0) and lengths.sum()>0
    point_cer=100*edits.sum(1)/lengths.sum();point_word=100*words.mean(1)
    mean_e,mean_w=edits.mean(0),words.mean(0)
    rng=np.random.default_rng(seed);conditional=[];crossed=[]
    for start in range(0,resamples,100):
        b=min(100,resamples-start);ids=rng.integers(n,size=(b,n));den=lengths[ids].sum(1)
        while np.any(den==0):
            empty=den==0;ids[empty]=rng.integers(n,size=(int(empty.sum()),n));den=lengths[ids].sum(1)
        conditional.append(np.stack([100*mean_e[ids].sum(1)/den,100*mean_w[ids].mean(1)],1))
        selected_seeds=rng.integers(s,size=(b,s))
        # Same image IDs for every method and sampled seed; no 5x837 pseudo-replication.
        e=edits[selected_seeds[:,:,None],ids[:,None,:]].mean(1)
        w=words[selected_seeds[:,:,None],ids[:,None,:]].mean(1)
        crossed.append(np.stack([100*e.sum(1)/den,100*w.mean(1)],1))
    image_ci=np.quantile(np.concatenate(conditional),[.025,.975],axis=0).T.tolist()
    crossed_ci=np.quantile(np.concatenate(crossed),[.025,.975],axis=0).T.tolist()
    def seed_interval(values):
        if len(values)<2:return None
        width=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
        return [float(values.mean()-width),float(values.mean()+width)]
    return {'n_seeds':s,'n_images':n,'characters_per_seed':int(lengths.sum()),'cer_improvement_pp':float(point_cer.mean()),'word_improvement_pp':float(point_word.mean()),'cer_per_seed_pp':point_cer.tolist(),'word_per_seed_pp':point_word.tolist(),'cer_improved_seeds':int((point_cer>0).sum()),'conditional_image_ci95':{'cer':image_ci[0],'word':image_ci[1]},'crossed_seed_image_ci95':{'cer':crossed_ci[0],'word':crossed_ci[1]},'paired_seed_t_ci95':{'cer':seed_interval(point_cer),'word':seed_interval(point_word)},'resamples':resamples,'bootstrap_seed':seed,'interpretation':'95% percentile intervals; image CI conditions on fitted models, crossed CI resamples both axes; small seed count limits generalization; unadjusted exploratory intervals'}

def existing():
    meta=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')
    mapping={(r['code'],r['seed']):local(r['reports']['last']) for r in meta['runs'] if r['code'] in ['E1','E2','E3-B']}
    mapping['TAG',42]=ROOT/'reproduction/results/textzoom/tag/TAG-v1-seed42-last.json'
    contrasts=[('E2','E1',[42,43,44]),('E3-B','E1',[42,43,44]),('E3-B','E2',[42,43,44]),('TAG','E1',[42]),('TAG','E2',[42]),('TAG','E3-B',[42])]
    results=[]
    for candidate,baseline,seeds in contrasts:
        a=[mapping[candidate,seed] for seed in seeds];b=[mapping[baseline,seed] for seed in seeds]
        arrays=paired_arrays(a,b)
        results.append({'candidate':candidate,'baseline':baseline,'seeds':seeds,**intervals(*arrays)})
        if len(seeds)>1:
            for i,seed in enumerate(seeds):results.append({'candidate':candidate,'baseline':baseline,'seeds':[seed],**intervals(arrays[0][i:i+1],arrays[1][i:i+1],arrays[2])})
    output={'status':'complete','scope':'existing fixed Last development predictions; no training or new inference','comparison':results,'files_sha256':{str(v.relative_to(ROOT)):hashlib.sha256(v.read_bytes()).hexdigest() for v in mapping.values()},'limits':['Same837 images reused across seeds, not2511 independent samples.','No scene IDs available: image bootstrap may understate shared-scene dependence.','Seed42 is a matched-seed comparison, not systematic cherry-picking by itself.','Overlapping mean±SD is not a test of equal method performance.','Development reuse and multiple exploratory comparisons prevent confirmatory claims.']}
    save(ROOT/'reproduction/results/textzoom/fd-five/existing-paired-bootstrap.json',output)
    for r in results:
        if len(r['seeds'])>1 or r['candidate']=='TAG':print(r['candidate'],'vs',r['baseline'],r['seeds'],'CER improvement',r['cer_improvement_pp'],'imageCI',r['conditional_image_ci95']['cer'],'crossedCI',r['crossed_seed_image_ci95']['cer'],flush=True)

if __name__=='__main__':existing()
