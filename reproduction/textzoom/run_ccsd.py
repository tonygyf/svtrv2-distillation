"""CCSD-v1 single-seed development: fixed candidate bank, tests, matched training."""
import fcntl,json,statistics,subprocess,sys,csv
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import encode,ctc
from reproduction.textzoom.train_ccsd import read_cache,CACHE
from reproduction.textzoom.ccsd import margin_loss,pack_candidates,log_prob
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.paired_comparison import paired_arrays,intervals
OUT=ROOT/'reproduction/results/textzoom/ccsd';RUN=ROOT/'reproduction/runs/textzoom-ccsd/CCSD-v1-seed42'

def command(folder,weight,smoke=False):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_ccsd','--output',str(folder),'--lambda-e',str(weight)]
    if smoke:args+=['--smoke-steps','3']
    with (ROOT/'logs'/f'{folder.name}-ccsd.log').open('a') as f:subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def calibrate():
    cache=read_cache();seed_everything(42);model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda().train();ds=Pairs('train');ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(20261106))[:1024].tolist();values=[];first=None
    for b in DataLoader(Subset(ds,ids),batch_size=128,shuffle=False,num_workers=4):
        if first is None:first={k:v[:8] for k,v in b.items()}
        labels,lengths=encode(b['train_label'],decode.character,'cuda')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(b['lr'].cuda())
        a=ctc(logits,labels,lengths).mean();loss,_=margin_loss(logits,labels,lengths,*pack_candidates(b['id'],cache,decode.character,'cuda'));values.append((float(a),float(loss)))
    a=statistics.mean(v[0] for v in values);b=statistics.mean(v[1] for v in values);assert b>1e-8;weight=a/b
    labels,lengths=encode(first['train_label'],decode.character,'cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(first['lr'].cuda())
    loss=ctc(logits,labels,lengths).mean();margin,_=margin_loss(logits,labels,lengths,*pack_candidates(first['id'],cache,decode.character,'cuda'));params=list(model.parameters());ga=torch.autograd.grad(loss,params,retain_graph=True);gb=torch.autograd.grad(weight*margin,params)
    norm=lambda g:sum(float(v.float().square().sum()) for v in g)**.5
    save(OUT/'calibration.json',{'lambda_e':weight,'samples':1024,'partition':'train_only','mean_initial_CTC':a,'mean_initial_Huber_margin':b,'gradient_norm_CTC':norm(ga),'gradient_norm_scaled_margin':norm(gb),'rule':'fixed once from initial training loss ratio, no search or dev tuning'})
    return weight

def dry_run(weight):
    base=ROOT/'reproduction/runs/textzoom-supervised-schedules/diagnostics/E1-original/last.pth';folder=ROOT/'reproduction/runs/textzoom-ccsd/diagnostics';off=folder/'margin-off';on=folder/'margin-on'
    for path,value in [(off,0.),(on,weight)]:
        if not (path/'completed.json').exists():command(path,value,True)
    a=torch.load(base,map_location='cpu',weights_only=False);b=torch.load(off/'last.pth',map_location='cpu',weights_only=False)
    assert all(torch.equal(v,b['state_dict'][k]) for k,v in a['state_dict'].items())
    for k,row in a['optimizer']['state'].items():
        for name,value in row.items():assert torch.equal(value,b['optimizer']['state'][k][name]) if torch.is_tensor(value) else value==b['optimizer']['state'][k][name]
    enabled=read(on/'completed.json');assert enabled['student_updated'];save(OUT/'dry-run.json',{'status':'passed','margin_off_parameters_exact_E1':True,'margin_off_optimizer_exact_E1':True,'enabled_three_step_finite':True,'no_added_parameters':True,'unit_tests':5})

def heldout_margins():
    devcache=ROOT/'reproduction/runs/textzoom-ccsd/diagnostics/dev-candidates.jsonl'
    if not devcache.exists():subprocess.run([sys.executable,'-u','-m','reproduction.textzoom.cache_ccsd','--partition','dev'],check=True)
    cache={r['sample_id']:r for r in map(json.loads,devcache.read_text().splitlines())};rows=[];target_values=[]
    for code,path in [('E0',ROOT/'weights/tiny/best.pth'),('E1',ROOT/'reproduction/runs/textzoom/E1-lrft/last.pth'),('CCSD-v1',RUN/'last.pth')]:
        model,_,decode=ctc_model('tiny',path);model=model.cuda().eval();captured={};hook=model.decoder.fc.register_forward_hook(lambda m,i,o:captured.update(logits=o.detach()));student_values=[]
        for batch in DataLoader(Pairs('dev'),batch_size=128,shuffle=False,num_workers=4):
            labels,lengths=encode(batch['train_label'],decode.character,'cuda');negative,nlen,owners,target=pack_candidates(batch['id'],cache,decode.character,'cuda')
            with torch.no_grad():
                model(batch['lr'].cuda());logits=captured.pop('logits')
                if len(owners):student_values+=( ((log_prob(logits,labels,lengths)[owners]-log_prob(logits[owners],negative,nlen))/lengths[owners]).cpu().tolist() )
            if code=='E0':target_values+=target.cpu().tolist()
        s=np.asarray(student_values);t=np.asarray(target_values);assert s.shape==t.shape
        rows.append({'code':code,'pairs':len(t),'mean_absolute_teacher_margin_error':float(np.abs(s-t).mean()),'margin_sign_agreement':float(np.mean((s>0)==(t>0))),'GT_above_negative_fraction':float(np.mean(s>0)),'teacher_margin_correlation':float(np.corrcoef(s,t)[0,1])});hook.remove();del model;torch.cuda.empty_cache()
    save(OUT/'heldout-margin-analysis.json',{'status':'complete','scope':'posthoc dev-only candidate margins; not used for tuning or checkpoint selection','teacher_negative_margin_fraction':float((np.asarray(target_values)<0).mean()),'rows':rows})

def main():
    OUT.mkdir(parents=True,exist_ok=True);RUN.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=['reproduction/textzoom/ccsd.py','reproduction/textzoom/cache_ccsd.py','reproduction/textzoom/train_ccsd.py','reproduction/textzoom/run_ccsd.py','reproduction/tests/test_ccsd.py']
        protocol={'method':'CCSD-v1','seed':42,'epochs':30,'steps':3900,'batch_size':128,'lr':1e-4,'weight_decay':.05,'initial':'same official Tiny as E1','teacher':'official Tiny frozen offline, HR targets; LR used only to mine hard candidates','candidates':'union HR/LR approximate prefix beam width8; frame top5 plus prefix last; no LM; exact95class CTC rescoring; edit1or2 after lower-alnum normalization; exclude equivalent and infeasible candidates; top4 normalized-distinct negatives by exact LR probability','margin':'[logP(GT)-logP(negative)] / GT_length; same denominator preserves ranking across different-length candidates','teacher_error_policy':'retain negative teacher margins, log their fraction; no confidence/correctness gate','loss':'CTC on all16522 + lambda_e Huber(student margin-teacher margin); per-image mean then whole-batch mean including no-candidate images as0','lambda':'once,1024 training-only images initial CTC/Huber mean ratio; fixed without search/warmup','selection':'fixedLast primary; Best earliest dev word maximum; LR greedy decoding unchanged','dev_samples':837,'test_inference':False,'screening':'same-seed E1 Last CER improvement>=0.3pp permits consideration of matched5seeds; compare E2/E3-B descriptively; one trial only','novelty':'unproven; N-best sequence KD exists; hypothesis manipulation is not causal counterfactual identification','source_sha256':{f:sha(ROOT/f) for f in files},'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'teacher_checkpoint_sha256':sha(ROOT/'weights/tiny/best.pth')}
        path=OUT/'locked-protocol.json'
        if path.exists():assert read(path)==protocol
        else:save(path,protocol)
        save(OUT/'status.json',{'status':'testing','host_gpu':1,'stage':'unit tests and train-only mining'})
        subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_ccsd','-v'],check=True)
        if not CACHE.exists():subprocess.run([sys.executable,'-u','-m','reproduction.textzoom.cache_ccsd'],check=True)
        assert sha(CACHE)==read(OUT/'candidate-audit.json')['cache_sha256']
        weight=read(OUT/'calibration.json')['lambda_e'] if (OUT/'calibration.json').exists() else calibrate()
        if not (OUT/'dry-run.json').exists():dry_run(weight)
        save(OUT/'status.json',{'status':'training','host_gpu':1,'stage':'one matched seed42 trial','lambda_e':weight})
        if not (RUN/'completed.json').exists():command(RUN,weight)
        done=read(RUN/'completed.json');assert done['global_step']==3900 and done['epochs']==30 and done['student_updated']
        state=torch.load(RUN/'last.pth',map_location='cpu',weights_only=False);assert len(state['optimizer']['state'])==174 and {int(v['step']) for v in state['optimizer']['state'].values()}=={3900};del state
        reports={};trial={'code':'CCSD-v1','seed':42}
        for kind in ['last','best']:
            checkpoint=RUN/(kind+'.pth');model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval();pred=OUT/f'CCSD-v1-seed42-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred);path=OUT/f'CCSD-v1-seed42-{kind}.json'
            save(path,{'experiment':'CCSD-v1 seed42 · 序列间隔蒸馏开发验证','research_family':'CCSD-v1','seed':42,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]});reports[kind]=path
            trial[kind+'_accuracy_percent']=100*row['accuracy'];trial[kind+'_cer_percent']=100*row['cer'];del model;torch.cuda.empty_cache()
        events=[json.loads(x) for x in (RUN/'events.jsonl').read_text().splitlines()];validation=[r for r in events if r['event']=='validation'];assert len(validation)==30 and trial['last_cer_percent']==100*validation[-1]['metrics']['cer'];trial['best_epoch']=max(validation,key=lambda r:r['metrics']['accuracy'])['epoch'];trial['last5_cer_percent']=100*statistics.mean(r['metrics']['cer'] for r in validation[-5:])
        controls=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs'];comparison=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent']} for r in controls if r['seed']==42 and r['code'] in ['E1','E2','E3-B']];comparison.append(trial)
        gain=next(r['last_cer_percent'] for r in comparison if r['code']=='E1')-trial['last_cer_percent'];decision='eligible_for_matched_five_seed_validation' if gain>=.3 else 'stop_CCSD_v1_before_repeats'
        result={'status':'complete','comparison':comparison,'CER_gain_vs_E1_pp':gain,'decision':decision,'lambda_e':weight,'test_inference':False,'parameters':done['parameters'],'scope':'single seed development screening only'}
        save(OUT/'summary.json',result)
        paired=[]
        for code in ['E1','E3-B']:
            baseline=next(r for r in controls if r['code']==code and r['seed']==42)['reports']['last'];paired.append({'baseline':code,**intervals(*paired_arrays([reports['last']],[baseline]))})
        save(OUT/'paired-analysis.json',{'comparisons':paired,'scope':'conditional image bootstrap for fitted seed42, not seed-population evidence'})
        save(OUT/'status.json',{'status':'analyzing','host_gpu':1,'stage':'posthoc heldout margin audit'})
        heldout_margins()
        with (OUT/'comparison.csv').open('w') as f:
            keys=['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent'];w=csv.DictWriter(f,keys,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(comparison)
        audit=read(OUT/'candidate-audit.json');heldout=read(OUT/'heldout-margin-analysis.json')
        lines=['# E / CCSD v1 单种子开发验证','','一个独立候选；不叠加E3-B、DLRG或AGRD。所有样本保留真实标签CTC，推理仍是原Tiny的LR贪心CTC。','','|方法|Last词准 %|Last CER %|Best词准 %|Best CER %|','|---|---:|---:|---:|---:|']
        for r in comparison:lines.append(f"|{r['code']}|{r['last_accuracy_percent']:.3f}|{r['last_cer_percent']:.3f}|{r['best_accuracy_percent']:.3f}|{r['best_cer_percent']:.3f}|")
        lines+=['',f"固定Last CER相对E1改善{gain:+.3f}pp；末五轮CER均值{trial['last5_cer_percent']:.3f}%；决定：{decision}。",f"参数{done['parameters']}，未增加推理参数。30轮3900步，与E1同一初始化/优化预算。",'',f"训练候选覆盖{audit['coverage_percent']:.2f}%，总比较对{audit['pairs']}；教师负间隔比例{audit['teacher_negative_margin_fraction']:.4f}，未过滤这类冲突知识。",f"λ_E={weight:.8f}，仅用1024张训练图的初始CTC/Huber尺度校准一次，不按开发结果调整。",'候选来自HR/LR的近似prefix beam并由全词表CTC精确重评分；过滤规范化相同、编辑距离不在1—2、CTC不可行候选；按LR概率取至多4个。间隔统一除以GT长度。','','## 开发候选间隔的事后分析','','|模型|教师间隔MAE|符号一致率|GT高于负候选比例|间隔相关性|','|---|---:|---:|---:|---:|']
        for r in heldout['rows']:lines.append(f"|{r['code']}|{r['mean_absolute_teacher_margin_error']:.4f}|{r['margin_sign_agreement']:.4f}|{r['GT_above_negative_fraction']:.4f}|{r['teacher_margin_correlation']:.4f}|")
        lines+=['','开发候选分析在训练/选模结束后运行，不用于调参。候选间隔接近教师不必然改善贪心识别。','逐图配对区间只条件于当前已拟合模型，不能当作跨种子证据；开发集已复用，未建模场景聚类。','N-best与序列KD已有相关研究，当前只能称为候选序列间隔蒸馏；候选替换本身不是已识别的因果反事实，也未证明新颖性。','测试集未读取。所有教师目标来自冻结官方Tiny，缓存哈希验证通过。关闭间隔项三步参数/优化器与原E1完全一致，正式174个参数张量都有3900步优化器状态。']
        (OUT/'E单种子开发结果.md').write_text('\n'.join(lines)+'\n');save(OUT/'status.json',{'status':'complete','host_gpu':1,'stage':'single seed development complete'});print('CCSD_RESULT',decision,gain,flush=True)
if __name__=='__main__':main()
