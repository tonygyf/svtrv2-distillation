"""Frozen, CPU-only teacher correctness, conditional transfer and edit-type analysis."""
import csv,hashlib,json,re,sys,warnings
from collections import Counter
from pathlib import Path
import numpy as np
import scipy,rapidfuzz
from scipy.stats import bootstrap,rankdata
from rapidfuzz.distance import Levenshtein

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/reliability-analysis'
SEEDS=[42,43,44]
CONTRASTS=[('E2','E1','ordinary_kd',True),('E3-B','E2','confidence_increment',True),('E3-A','E2','correctness_reference',False)]
EDGES=[0,.5,.8,.9,.95,1.0000001]
LABELS=['0–0.5','0.5–0.8','0.8–0.9','0.9–0.95','0.95–1']

def read(p):return json.loads(Path(p).read_text())
def local(p):return Path(str(p).replace('/workspace',str(ROOT)))
def normalize(text):return re.sub('[^a-zA-Z0-9]','',text).lower()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,data):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def write_csv(name,rows):
    if not rows:return
    path=OUT/name;tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    tmp.replace(path)
def records(path):
    out={}
    for line in Path(path).open():
        row=json.loads(line);assert row['sample_id'] not in out;out[row['sample_id']]=row
    return out

def prediction_files(report):
    p=local(report);meta=read(p);return sorted(p.parent.glob(meta['predictions_glob']))
def predictions(report,expected):
    out={}
    for path in prediction_files(report):
        for line in path.open():
            r=json.loads(line)
            if r['view']!='lr':continue
            key=r['sample_id'];assert key not in out
            gt,pred=normalize(r['ground_truth']),normalize(r['prediction'])
            assert r['correct']==(gt==pred)
            out[key]={'gt':gt,'pred':pred}
    assert len(out)==expected,(report,len(out),expected)
    return out

def auc(score,correct):
    correct=np.asarray(correct,bool);n=int(correct.sum());m=len(correct)-n
    if n==0 or m==0:return float('nan')
    return float((rankdata(score)[correct].sum()-n*(n+1)/2)/(n*m))
def correlation(x,y):
    denominator=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/denominator) if denominator else float('nan')
def strata_labels(base_errors,lengths):
    return np.minimum(np.asarray(base_errors),2)*3+np.digitize(lengths,[5,8])
def eligible_mask(groups):
    labels,counts=np.unique(groups,return_counts=True)
    return np.isin(groups,labels[counts>=10])
def conditional_rank(score,benefit,groups,eligible):
    x=np.zeros(len(score));y=np.zeros(len(score))
    for group in np.unique(groups[eligible]):
        take=eligible&(groups==group);n=int(take.sum())
        if n<2:continue
        x[take]=(rankdata(score[take])-(n+1)/2)/n
        y[take]=(rankdata(benefit[take])-(n+1)/2)/n
    return correlation(x[eligible],y[eligible])
def classify(points,interval):
    if len(points)!=3 or not all(v is not None and np.isfinite(v) for v in points):return '证据不足'
    if interval is None or not all(np.isfinite(v) for v in interval):return '证据不足'
    if all(v>0 for v in points) and interval[0]>0:return '支持'
    if all(v<0 for v in points) and interval[1]<0:return '反向'
    return '证据不足'
def finite(value):return float(value) if np.isfinite(value) else None

def resample(statistic,n,level):
    # One index sample is shared by teacher scores and all three students.
    with warnings.catch_warnings(record=True) as captured:
        result=bootstrap((np.arange(n),),statistic,vectorized=False,paired=True,n_resamples=5000,confidence_level=level,method='BCa',rng=np.random.default_rng(20261105),batch=100)
    low=np.atleast_1d(result.confidence_interval.low);high=np.atleast_1d(result.confidence_interval.high)
    distribution=np.atleast_2d(result.bootstrap_distribution)
    valid=np.mean(np.isfinite(distribution),axis=-1)
    return [[finite(a),finite(b)] if np.isfinite(a) and np.isfinite(b) else None for a,b in zip(low,high)],valid.tolist(),sorted({str(w.message) for w in captured})

def teacher_analysis(rows,do_interval):
    values=list(rows.values());score=np.array([r['teacher_confidence'] for r in values]);correct=np.array([r['teacher_correct'] for r in values],bool)
    assert np.isfinite(score).all() and ((0<=score)&(score<=1)).all()
    result={'samples':len(values),'correct':int(correct.sum()),'accuracy_percent':100*float(correct.mean()),'auc':auc(score,correct),'quadrants':[],'bins':[]}
    for high in [True,False]:
        take=score>=.9 if high else score<.9;n=int(take.sum());right=int(correct[take].sum())
        result['quadrants'].append({'confidence':'≥0.9' if high else '<0.9','samples':n,'teacher_correct':right,'teacher_wrong':n-right,'teacher_accuracy_percent':100*right/n if n else None,'fraction_of_all_percent':100*n/len(values)})
    for index,(left,right) in enumerate(zip(EDGES,EDGES[1:])):
        take=(score>=left)&(score<right);n=int(take.sum())
        result['bins'].append({'bin':LABELS[index],'samples':n,'mean_score':float(score[take].mean()) if n else None,'teacher_correct':int(correct[take].sum()),'accuracy_percent':100*float(correct[take].mean()) if n else None})
    if do_interval:
        ci,valid,warn=resample(lambda ids:auc(score[ids],correct[ids]),len(score),.95)
        result.update(auc_ci95=ci[0],valid_resample_fraction=valid[0],warnings=warn)
        result['conclusion']='支持' if ci[0] is not None and ci[0][0]>.5 else '反向' if ci[0] is not None and ci[0][1]<.5 else '证据不足'
    return result

def errors(gt,pred):
    operations=Levenshtein.editops(gt,pred);counts=Counter(op.tag for op in operations);confusion=Counter()
    for op in operations:
        a=gt[op.src_pos] if op.tag!='insert' else '∅';b=pred[op.dest_pos] if op.tag!='delete' else '∅';confusion[(op.tag,a,b)]+=1
    assert sum(counts.values())==Levenshtein.distance(gt,pred)
    return counts,confusion

def decomposition(models,report_map,expected,scope):
    totals=[];changes=[];matrices=[];cache={};outcomes=[]
    for (code,seed),preds in models.items():
        count=Counter();matrix=Counter();chars=0;word_correct=0
        for key,r in preds.items():
            edits,conf=errors(r['gt'],r['pred']);count.update(edits);matrix.update(conf);chars+=len(r['gt']);word_correct+=r['gt']==r['pred']
        meta=read(local(report_map[(code,seed)]));reported=sum(r['character_errors'] for r in meta['rows'] if r['condition']=='lr')
        assert sum(count.values())==reported and len(preds)==expected
        totals.append({'scope':scope,'code':code,'seed':seed,'samples':expected,'substitutions':count['replace'],'deletions':count['delete'],'insertions':count['insert'],'character_errors':sum(count.values()),'characters':chars,'correct_words':word_correct,'cer_percent':100*sum(count.values())/chars})
        cache[(code,seed)]=(count,matrix)
    contrasts=CONTRASTS if scope=='development' else CONTRASTS[:1]
    for candidate,baseline,label,primary in contrasts:
        keys=set().union(*(cache[(code,seed)][1].keys() for code in [candidate,baseline] for seed in SEEDS))
        for seed in SEEDS:
            a,b=cache[(candidate,seed)][0],cache[(baseline,seed)][0]
            changes.append({'scope':scope,'contrast':label,'candidate':candidate,'baseline':baseline,'seed':seed,'substitution_change':a['replace']-b['replace'],'deletion_change':a['delete']-b['delete'],'insertion_change':a['insert']-b['insert'],'total_edit_change':sum(a.values())-sum(b.values())})
            base,cand=models[(baseline,seed)],models[(candidate,seed)];groups={k:{'samples':0,'edit_improvement':0,'gains':0,'harms':0} for k in ['all','still_wrong','became_correct','became_wrong','both_correct']}
            for key,r in base.items():
                c=cand[key];assert r['gt']==c['gt'];bc=r['gt']==r['pred'];cc=c['gt']==c['pred'];group='both_correct' if bc and cc else 'became_wrong' if bc else 'became_correct' if cc else 'still_wrong'
                improvement=Levenshtein.distance(r['gt'],r['pred'])-Levenshtein.distance(c['gt'],c['pred'])
                for name in ['all',group]:
                    g=groups[name];g['samples']+=1;g['edit_improvement']+=improvement;g['gains']+=not bc and cc;g['harms']+=bc and not cc
            assert sum(groups[k]['edit_improvement'] for k in groups if k!='all')==groups['all']['edit_improvement']
            outcomes.append({'scope':scope,'contrast':label,'seed':seed,'groups':groups})
        cells=[]
        for op,truth,pred in sorted(keys):
            values=[cache[(candidate,s)][1][(op,truth,pred)]-cache[(baseline,s)][1][(op,truth,pred)] for s in SEEDS]
            row={'scope':scope,'contrast':label,'operation':op,'truth':truth,'prediction':pred,'change_mean':float(np.mean(values)),**{f'seed{s}_change':v for s,v in zip(SEEDS,values)}}
            matrices.append(row);cells.append(row)
    return {'totals':totals,'changes':changes,'confusions':matrices,'word_outcomes':outcomes}

def transfer_analysis(models,teacher,ids):
    scores=np.array([teacher[k]['teacher_confidence'] for k in ids]);lengths=np.array([len(models[('E1',42)][k]['gt']) for k in ids]);results=[];cells=[];bins=[]
    for candidate,baseline,label,primary in CONTRASTS:
        benefits=[];strata=[];eligible=[];points=[]
        for seed in SEEDS:
            base,cand=models[(baseline,seed)],models[(candidate,seed)]
            e0=np.array([Levenshtein.distance(base[k]['gt'],base[k]['pred']) for k in ids]);e1=np.array([Levenshtein.distance(cand[k]['gt'],cand[k]['pred']) for k in ids]);benefit=e0-e1;groups=strata_labels(e0,lengths);mask=eligible_mask(groups)
            benefits.append(benefit);strata.append(groups);eligible.append(mask);points.append(conditional_rank(scores,benefit,groups,mask))
            for group in np.unique(groups):
                take=groups==group;gained=(e0>0)&(e1==0);harmed=(e0==0)&(e1>0);wrong=int(((e0>0)&take).sum());correct=int(((e0==0)&take).sum())
                cells.append({'contrast':label,'seed':seed,'base_error_group':['0','1','≥2'][int(group)//3],'word_length_group':['≤4','5–7','≥8'][int(group)%3],'samples':int(take.sum()),'included_in_primary':bool(mask[take].all()),'mean_confidence':float(scores[take].mean()),'mean_edit_improvement':float(benefit[take].mean()),'gains':int((gained&take).sum()),'gain_eligible_base_wrong':wrong,'gain_rate_percent':100*int((gained&take).sum())/wrong if wrong else None,'harms':int((harmed&take).sum()),'harm_eligible_base_correct':correct,'harm_rate_percent':100*int((harmed&take).sum())/correct if correct else None})
            for index,(left,right) in enumerate(zip(EDGES,EDGES[1:])):
                take=(scores>=left)&(scores<right);n=int(take.sum());wrong=int(((e0>0)&take).sum());correct=int(((e0==0)&take).sum());gain=int(((e0>0)&(e1==0)&take).sum());harm=int(((e0==0)&(e1>0)&take).sum())
                bins.append({'contrast':label,'seed':seed,'bin':LABELS[index],'samples':n,'baseline_wrong':wrong,'baseline_correct':correct,'gains':gain,'harms':harm,'gain_rate_percent':100*gain/wrong if wrong else None,'harm_rate_percent':100*harm/correct if correct else None,'mean_edit_improvement':float(benefit[take].mean()) if n else None})
        def statistic(selection):
            values=[conditional_rank(scores[selection],b[selection],g[selection],m[selection]) for b,g,m in zip(benefits,strata,eligible)]
            return np.array([*values,np.mean(values)])
        level=.975 if primary else .95
        print('BOOTSTRAP',label,'points',points,flush=True)
        if all(np.isfinite(v) for v in points):intervals,valid,warn=resample(statistic,len(ids),level)
        else:intervals=[None]*4;valid=[0]*4;warn=['Undefined conditional correlation in at least one seed']
        conclusion=classify(points,intervals[3]) if valid[3]>=.95 else '证据不足'
        results.append({'contrast':label,'candidate':candidate,'baseline':baseline,'primary':primary,'samples':len(ids),'eligible_samples_by_seed':[int(m.sum()) for m in eligible],'seeds':SEEDS,'per_seed_rho':[finite(v) for v in points],'mean_rho':finite(np.mean(points)),'ci_level':level,'mean_rho_ci':intervals[3],'per_seed_ci':intervals[:3],'valid_resample_fraction':valid[3],'conclusion':conclusion,'warnings':warn})
    return results,cells,bins

def input_manifest(summary):
    paths={ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json',ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl',ROOT/'reproduction/runs/textzoom-e3/diagnostics/dev-reliability.jsonl',ROOT/'reproduction/results/textzoom/teacher-transfer-analysis.json'}
    for run in summary['runs']:
        report=local(run['reports']['last']);paths.add(report);paths.update(prediction_files(report))
    legacy=read(ROOT/'reproduction/results/textzoom/followup/repeat-completed.json')
    for run in legacy['experiments']:
        report=local(run['reports']['last']);paths.add(report);paths.update(prediction_files(report))
    return [{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(paths)]

def main():
    OUT.mkdir(parents=True,exist_ok=True);summary=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json');assert summary['status']=='complete'
    protocol={'stage':'frozen two-level observational analysis','analysis_source_sha256':sha(Path(__file__)),'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'rapidfuzz':rapidfuzz.__version__},'grill_me_decisions':['Separate teacher correctness from transfer value','E2 vs E1 and E3-B vs E2 are distinct primary comparisons; E3-A vs E2 is reference','Control baseline error severity and word length','Require all three seed directions plus paired-image uncertainty interval; otherwise insufficient or reverse'],'data':'development 837 primary; training cache descriptive; legacy test 4373 edit decomposition posthoc only','no_training':True,'no_new_inference':True,'selection':'Last fixed30 epochs only; no checkpoint, score or threshold tuning','score':'existing length-normalized CTC transcript probability; not calibrated P(correct)','teacher_primary':'ROC AUC with 95% BCa paired-image bootstrap interval; null 0.5','benefit':'baseline edit count minus candidate edit count; positive means fewer character errors','strata':'baseline edit count 0/1/>=2 x normalized GT length <=4/5-7/>=8','stratum_eligibility':'original group n>=10, fixed before resampling; no outcome-based exclusion or merging','main_statistic':'Within each eligible stratum, average tied ranks centered and divided by stratum n; pooled Pearson correlation of these centered scaled ranks. Arithmetic mean of three seed correlations. Positive is higher score associated with more edit improvement. This is a defined conditional rank statistic, not a causal effect.','resampling':'5000 BCa draws of 837 image IDs, same ID sample for every seed; recompute conditional ranks per draw; seed=20261105','primary_intervals':'97.5% per two primary contrasts (Bonferroni familywise .05); reference 95%; require >=95% finite draws','decision':'support if all three point estimates >0 and mean CI low>0; reverse if all <0 and CI high<0; otherwise insufficient','bins':'[0,.5,.8,.9,.95,1], high>=.9 from prior fixed diagnostics; descriptive only','error_types':'RapidFuzz editops(GT,pred), fixed deterministic minimum path; alternative equal-cost alignments can change S/D/I attribution','existing_results_known':True,'limits':['Exploratory analysis of a reused development set, not an independently preregistered confirmation.','Image-ID bootstrap cannot account for unknown scene-level dependencies.','Intervals condition on these three trained models; they do not estimate uncertainty over all training seeds.','Coarse strata do not remove all image-quality or difficulty confounding.'],'inputs':input_manifest(summary)}
    locked=OUT/'locked-analysis-protocol.json'
    if locked.exists():assert read(locked)==protocol,'Analysis protocol or inputs changed; do not silently overwrite'
    else:save(locked,protocol)
    teacher=records(ROOT/'reproduction/runs/textzoom-e3/diagnostics/dev-reliability.jsonl');train=records(ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl');assert len(teacher)==837 and len(train)==16522
    report_map={(r['code'],r['seed']):r['reports']['last'] for r in summary['runs']};models={key:predictions(report,837) for key,report in report_map.items()};ids=sorted(teacher)
    assert all(set(p)==set(ids) for p in models.values())
    for key in ids:assert all(p[key]['gt']==normalize(teacher[key]['ground_truth']) for p in models.values())
    assert all(bool(r['teacher_correct'])==(normalize(r['teacher_prediction'])==normalize(r['ground_truth'])) for r in [*teacher.values(),*train.values()])
    assert all(k.startswith(('train1/','train2/')) for k in ids)
    tdev=teacher_analysis(teacher,True);ttrain=teacher_analysis(train,False);print('TEACHER',tdev['auc'],tdev['auc_ci95'],flush=True)
    associations,cells,bins=transfer_analysis(models,teacher,ids);dev_errors=decomposition(models,report_map,837,'development')
    legacy=read(ROOT/'reproduction/results/textzoom/followup/repeat-completed.json')['experiments'];legacy_reports={(r['family'],r['seed']):r['reports']['last'] for r in legacy};legacy_models={k:predictions(p,4373) for k,p in legacy_reports.items()};test_errors=decomposition(legacy_models,legacy_reports,4373,'legacy_test_posthoc')
    prior=read(ROOT/'reproduction/results/textzoom/teacher-transfer-analysis.json')
    observations={'scope':'legacy E2 vs E1 test observations, not E3 development','source_sha256':sha(ROOT/'reproduction/results/textzoom/teacher-transfer-analysis.json'),'test_images':4373,'teacher_correct_images':4037,'teacher_wrong_images':336,'net_words_by_seed':[{'seed':r['seed'],'teacher_correct_net':r['groups']['teacher_correct']['gains']-r['groups']['teacher_correct']['harms'],'teacher_wrong_net':r['groups']['teacher_wrong']['gains']-r['groups']['teacher_wrong']['harms'],'teacher_wrong_cer_change_pp':r['groups']['teacher_wrong']['cer_change_pp']} for r in prior['runs']],'adapted_teacher_seed42':prior['adapted_teacher_seed42']['groups'],'interpretation':'Positive net word corrections do not rule out individual harm or CER deterioration; they do not prove a causal transfer mechanism.'}
    save(OUT/'frozen-observations.json',observations)
    result={'status':'complete','scope':'development_primary','dev_images':837,'seeds':SEEDS,'no_training':True,'no_new_inference':True,'teacher_dev':tdev,'teacher_train_descriptive':ttrain,'associations':associations,'strata':cells,'benefit_bins':bins,'development_errors':dev_errors,'legacy_test_posthoc_errors':test_errors,'protocol_sha256':sha(locked),'frozen_observations':observations}
    save(OUT/'reliability-analysis.json',result)
    write_csv('conditional-associations.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in associations]);write_csv('strata.csv',cells);write_csv('benefit-bins.csv',bins)
    write_csv('edit-types.csv',dev_errors['changes']+test_errors['changes']);write_csv('confusion-changes.csv',dev_errors['confusions']+test_errors['confusions'])
    print(json.dumps({'teacher_auc':tdev['auc'],'teacher_ci':tdev['auc_ci95'],'associations':associations},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
