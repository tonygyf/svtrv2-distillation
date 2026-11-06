"""Full five-seed C study: supervised curriculum, static KD, and stage teacher relay."""
import csv,fcntl,json,statistics,subprocess,sys,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Subset
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.train import encode,ctc,digest
from reproduction.textzoom.staged_transfer import domain,MID_SIZES
from reproduction.textzoom.evaluate import evaluate,decode_logits
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import paired_arrays,intervals
OUT=ROOT/'reproduction/results/textzoom/staged-transfer';RUN=ROOT/'reproduction/runs/textzoom-staged-transfer'
SEEDS=[42,43,44,123,2024];CODES=['C-Sup','C-FixedKD','C-RelayKD']
def local(p):return Path(str(p).replace('/workspace',str(ROOT)))

def command(code,seed,folder,smoke=False,direct=False):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_staged_transfer','--method',code,'--seed',str(seed),'--output',str(folder)]
    if smoke:args+=['--smoke-steps','3']
    if direct:args+=['--direct']
    with (ROOT/'logs'/f'{folder.name}-stage-C.log').open('a') as f:subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def preflight():
    seed_everything(20261106);model,_,dec=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda().eval().requires_grad_(False);before=digest(model);raw={};hook=model.decoder.fc.register_forward_hook(lambda m,i,o:raw.update(logits=o.detach()));counts={level:{'correct':0,'nll':0.,'samples':0} for level in range(4)}
    ds=Pairs('train');indices=torch.randperm(len(ds),generator=torch.Generator().manual_seed(20261106))[:1024].tolist()
    with torch.no_grad():
        for b in DataLoader(Subset(ds,indices),batch_size=128,num_workers=4,shuffle=False):
            hr,lr=b['hr'].cuda(),b['lr'].cuda();labels,lengths=encode(b['train_label'],dec.character,'cuda')
            for level in range(4):
                x=domain(hr,lr,level);assert x.shape==hr.shape and x.min()>=-1.00001 and x.max()<=1.00001
                model(x);logits=raw.pop('logits');r=counts[level];r['samples']+=len(x);r['nll']+=float(ctc(logits,labels,lengths).sum());r['correct']+=sum(normalize(p)==normalize(g) for p,g in zip(decode_logits(logits,dec.character),b['word']))
    hook.remove();assert digest(model)==before
    rows=[{'level':level,'domain':['paired HR','HR down7x28 up32x128','HR down5x20 up32x128','paired actual LR'][level],'samples':r['samples'],'accuracy_percent':100*r['correct']/r['samples'],'mean_label_CTC':r['nll']/r['samples']} for level,r in counts.items()]
    save(OUT/'quality-preflight.json',{'status':'complete','scope':'1024 fixed training-only pairs; no size search or validation tuning','rows':rows,'teacher_frozen':True,'note':'Nominal quality order is not guaranteed for every real pair; this is not a physical degradation-identification claim.'})

def equivalent(a,b):
    left=torch.load(a,map_location='cpu',weights_only=False);right=torch.load(b,map_location='cpu',weights_only=False)
    assert all(torch.equal(v,right['state_dict'][k]) for k,v in left['state_dict'].items())
    assert left['optimizer']['state'].keys()==right['optimizer']['state'].keys()
    for k,row in left['optimizer']['state'].items():
        for name,v in row.items():assert torch.equal(v,right['optimizer']['state'][k][name]) if torch.is_tensor(v) else v==right['optimizer']['state'][k][name]

def dry_run():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_staged_transfer','-v'],check=True)
    diag=RUN/'diagnostics';baseE1=ROOT/'reproduction/runs/textzoom-supervised-schedules/diagnostics/E1-original/last.pth';baseE2=diag/'E2-original'
    if not (baseE2/'completed.json').exists():
        with (ROOT/'logs/C-E2-original-smoke.log').open('a') as f:subprocess.run([sys.executable,'-m','reproduction.textzoom.train','--name','C-E2-original','--seed','42','--epochs','1','--teacher',str(ROOT/'weights/tiny/best.pth'),'--output',str(baseE2),'--smoke-steps','3'],stdout=f,stderr=subprocess.STDOUT,check=True)
    for name,code,direct in [('sup-direct','C-Sup',True),('fixed-direct','C-FixedKD',True),('relay-direct','C-RelayKD',True),('fixed-curriculum','C-FixedKD',False),('relay-curriculum','C-RelayKD',False)]:
        if not (diag/name/'completed.json').exists():command(code,42,diag/name,True,direct)
    equivalent(baseE1,diag/'sup-direct/last.pth');equivalent(baseE2/'last.pth',diag/'fixed-direct/last.pth');equivalent(baseE2/'last.pth',diag/'relay-direct/last.pth');equivalent(diag/'fixed-curriculum/last.pth',diag/'relay-curriculum/last.pth')
    save(OUT/'dry-run.json',{'status':'passed','unit_tests':3,'direct_supervised_exact_E1':True,'direct_fixed_and_relay_exact_E2':True,'stage1_fixed_and_relay_exact':True,'teacher_copy_RNG_neutral':True})

def eval_dev(code,seed,folder,kind):
    output=OUT/f'{code}-seed{seed}-{kind}.json';checkpoint=folder/(kind+'.pth')
    if output.exists():assert read(output)['checkpoint_sha256']==sha(checkpoint);return str(output)
    model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval();pred=OUT/f'{code}-seed{seed}-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred);del model;torch.cuda.empty_cache()
    save(output,{'experiment':f'{code} · seed{seed} · C五种子阶段迁移','research_family':code,'seed':seed,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]});return str(output)

def collect(job):
    folder=local(job['folder']);code,seed=job['code'],job['seed'];done=read(folder/'completed.json');cfg=read(folder/'config.json')
    assert done['global_step']==3900 and done['epochs']==30 and done['exposures']==495660 and not done['smoke'] and done['student_updated'] and done['parameters']==5128255
    assert cfg['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    assert [r['created_at_step'] for r in done['teacher_history']]==[0,1300,2600] and done['teacher_unchanged_within_each_stage']
    if code=='C-RelayKD':
        assert done['teacher_history'][1]['teacher_state_sha256']==done['boundary_hashes']['10'] and done['teacher_history'][2]['teacher_state_sha256']==done['boundary_hashes']['20']
    if code=='C-FixedKD':assert len({r['teacher_state_sha256'] for r in done['teacher_history']})==1
    reports={kind:eval_dev(code,seed,folder,kind) for kind in ['last','best']};events=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];v=[r for r in events if r['event']=='validation'];assert len(v)==30
    result={'code':code,'seed':seed,'folder':str(folder),'reports':reports,'steps':3900,'best_epoch':max(v,key=lambda r:r['metrics']['accuracy'])['epoch'],'boundary_hashes':done['boundary_hashes'],'teacher_history':done['teacher_history']}
    for kind in ['last','best']:
        row=read(local(reports[kind]))['rows'][0]
        for key in ['accuracy','cer']:result[kind+'_'+key+'_percent']=100*row[key]
    assert result['last_cer_percent']==100*v[-1]['metrics']['cer'] and result['best_accuracy_percent']==100*max(r['metrics']['accuracy'] for r in v)
    for key in ['accuracy','cer']:result['last5_'+key+'_percent']=100*statistics.mean(r['metrics'][key] for r in v[-5:])
    return result

def report(data):
    codes=['E1','E3-B']+CODES;lookup={(r['code'],r['seed']):r for r in data['controls']+data['runs']};aggregate=[]
    for code in codes:
        r={'code':code,'seeds':SEEDS,'n':5}
        for kind in ['last','best','last5']:
            for metric in ['accuracy_percent','cer_percent']:
                values=[lookup[code,s][kind+'_'+metric] for s in SEEDS];valid=all(v is not None for v in values)
                r[kind+'_'+metric+'_mean']=statistics.mean(values) if valid else None;r[kind+'_'+metric+'_std']=statistics.stdev(values) if valid else None
        aggregate.append(r)
    comparisons=[]
    for candidate,baseline in [('C-RelayKD','E1'),('C-RelayKD','C-Sup'),('C-RelayKD','C-FixedKD'),('C-RelayKD','E3-B'),('C-FixedKD','C-Sup'),('C-Sup','E1')]:
        a=[lookup[candidate,s]['reports']['last'] for s in SEEDS];b=[lookup[baseline,s]['reports']['last'] for s in SEEDS]
        comparisons.append({'candidate':candidate,'baseline':baseline,'seeds':SEEDS,**intervals(*paired_arrays(a,b))})
    main=comparisons[0];vs_sup=comparisons[1];vs_fixed=comparisons[2]
    absolute=main['cer_improvement_pp']>=.3 and main['cer_improved_seeds']>=4
    extra=all(r['cer_improvement_pp']>0 and r['cer_improved_seeds']>=4 for r in [vs_sup,vs_fixed])
    decision='eligible_for_independent_confirmation' if absolute and extra else 'C_relay_not_supported_under_fixed_protocol'
    result={'status':'complete','aggregate':aggregate,'comparisons':comparisons,'absolute_gain_rule_passed':absolute,'added_relay_benefit_rule_passed':extra,'decision':decision,'test_evaluated':False,'scope':'five matched seeds on reused dev; not independent confirmation'};save(OUT/'analysis.json',result)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,list(aggregate[0]),lineterminator='\n');w.writeheader();w.writerows(aggregate)
    with (OUT/'paired-seed-differences.csv').open('w') as f:
        w=csv.DictWriter(f,['candidate','baseline','seed','CER_improvement_pp','word_improvement_pp'],lineterminator='\n');w.writeheader()
        for r in comparisons:
            for i,seed in enumerate(SEEDS):w.writerow({'candidate':r['candidate'],'baseline':r['baseline'],'seed':seed,'CER_improvement_pp':r['cer_per_seed_pp'][i],'word_improvement_pp':r['word_per_seed_pp'][i]})
    lines=['# C 阶段式知识迁移 · 完整五种子对照','','15次新训练，E1/E3-B各5种子已有结果复用。所有新训练每次30轮3900步，仅主机GPU1串行。','','|方法|Last词准 % ± SD|Last CER % ± SD|','|---|---:|---:|']
    for r in aggregate:lines.append(f"|{r['code']}|{r['last_accuracy_percent_mean']:.3f} ± {r['last_accuracy_percent_std']:.3f}|{r['last_cer_percent_mean']:.3f} ± {r['last_cer_percent_std']:.3f}|")
    lines+=['','## 配对比较','','正数表示候选更好。区间95%，10000次重采样；图像区间条件于当前模型，双向区间重采样种子及相同图像ID。没有多重比较/场景聚类校正，开发集被复用。','','|候选 / 对照|CER改善pp|改善种子|种子+图像CI|种子配对t区间|','|---|---:|---:|---|---|']
    for r in comparisons:lines.append(f"|{r['candidate']} / {r['baseline']}|{r['cer_improvement_pp']:+.3f}|{r['cer_improved_seeds']}/5|{r['crossed_seed_image_ci95']['cer']}|{r['paired_seed_t_ci95']['cer']}|")
    lines+=['','## 每个种子的固定Last','','|Seed|E1 CER|E3-B CER|C-Sup CER|C-FixedKD CER|C-RelayKD CER|','|---|---:|---:|---:|---:|---:|']
    for seed in SEEDS:lines.append('|'+str(seed)+'|'+'|'.join(f"{lookup[c,seed]['last_cer_percent']:.3f}" for c in codes)+'|')
    lines+=['','## 协议与解释','', '中间域是HR分别降到7×28、5×20再升回32×128，最终域为真实成对LR。各阶段10轮，所有三组拥有完全相同的输入课程、样本暴露495660及优化步数；不做HR/LR像素混合。','C-Sup仅CTC；C-FixedKD始终用原始官方HR教师；C-RelayKD在固定Last边界1300/2600步复制学生为冻结教师，分别以先前域Q1/Q2指导下一域。所有学生全参数训练，教师在阶段内不更新，不做交替反传或额外教师优化。','KD复用原E2的K4 Monte Carlo CTC转写交叉熵，系数1，只在最初130步预热。优化器/学习率和学生参数跨阶段连续；快照不由开发/测试集挑选。','Teacher身份和指导输入域在Relay中一同改变，因此本矩阵识别的是整体接力机制，不能单独归因到权重刷新或输入域切换。','同一课程的监督与固定KD控制可限制“只是多看数据/只是课程”的解释；本实验不增加独立样本或训练轮数。真实LR与合成中间域不保证每个样本都严格单调退化。','中间域尺寸在固定1024张训练图上按Teacher CTC难度选择，目标为HR至真实LR平均CTC落差的1/3、2/3；原24×96/16×64预检过于接近HR，旧版预检与部分运行保留在preflight-v1-rejected及diagnostics。该选择未使用开发结果。','这不是原Bright-to-Dark检测器的原样复现，不能声称验证了真实暗光识别。','继续规则：Relay对E1平均CER改善≥0.3pp且≥4/5；并分别优于同课程C-Sup和C-FixedKD（均值>0且≥4/5）。该规则只是开发筛选，不是显著性检验。','',decision]
    (OUT/'C阶段迁移五种子结果.md').write_text('\n'.join(lines)+'\n');print('C_RESULT',decision,flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=['reproduction/textzoom/calibrate_C_domains.py','reproduction/textzoom/staged_transfer.py','reproduction/textzoom/train_staged_transfer.py','reproduction/textzoom/run_staged_transfer.py','reproduction/tests/test_staged_transfer.py','reproduction/textzoom/train.py','reproduction/textzoom/paired_comparison.py']
        protocol={'version':2,'domain_calibration_sha256':sha(OUT/'domain-calibration.json'),'domain_selection':'fixed training-only teacher CTC gap thirds; rejected nearly-HR v1 preflight retained, no dev outcome used','methods':CODES,'seeds':SEEDS,'new_jobs':15,'reused_controls':'E1 and E3-B five each','epochs':30,'steps':3900,'stage_boundaries':[1300,2600,3900],'stage_epochs':[10,10,10],'intermediate_inputs':['HR down7x28→up32x128','HR down5x20→up32x128','paired actual LR'],'resize':'torch bicubic align_cornersFalse antialiasTrue, clamp[-1,1]','teacher_inputs_fixed':['HR','HR','HR'],'teacher_inputs_relay':['HR','Q1','Q2'],'teacher_snapshots':'fixed Student stage Last at1300/2600, not dev-selected','KD':'unchanged E2 MC CTC transcript CE K4 T1 lambda1, first130 global updates warmup only','optimizer':'AdamW1e-4 wd.05 cosine3900 bf16 clip5, no resets','student_initial':'official Tiny, same E1','data':'16522 train/837 dev, same sample order for matched seed,495660 exposures per run','primary':'fixedLast CER; Best earliest dev word maximum supplemental','continue_rule':'Relay vs E1 CER mean>=0.3pp and>=4/5; Relay vs each same-curriculum control mean>0 and>=4/5; exploratory dev rule','test_evaluated':False,'scope':'cross-resolution candidate, not literal original dark-detection bilevel reproduction','source_sha256':{f:sha(ROOT/f) for f in files},'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'checkpoint_sha256':sha(ROOT/'weights/tiny/best.pth')}
        p=OUT/'locked-protocol.json'
        if p.exists():assert read(p)==protocol,'C source/protocol changed'
        else:save(p,protocol)
        controls=[r for r in read(ROOT/'reproduction/results/textzoom/fd-five/summary.json')['runs'] if r['code'] in ['E1','E3-B']];assert len(controls)==10
        jobs=[{'code':c,'seed':s,'folder':str(RUN/f'{c}-seed{s}'),'status':'queued'} for s in SEEDS for c in CODES]
        data={'status':'checking','host_gpu':1,'jobs':jobs,'controls':controls,'runs':[],'current':None,'started_unix':time.time(),'test_evaluated':False};save(OUT/'summary.json',data)
        try:
            if not (OUT/'quality-preflight.json').exists():preflight()
            if not (OUT/'dry-run.json').exists():dry_run()
            for job in jobs:
                code,seed,folder=job['code'],job['seed'],local(job['folder']);data['status']='running';data['current']={'code':code,'seed':seed};job['status']='training';save(OUT/'summary.json',data)
                if not (folder/'completed.json').exists():print('TRAIN',code,seed,flush=True);command(code,seed,folder)
                job['status']='evaluating';save(OUT/'summary.json',data);data['runs'].append(collect(job));job['status']='complete';save(OUT/'summary.json',data);print('COLLECTED',code,seed,flush=True)
                if code=='C-RelayKD':
                    other=next(r for r in data['runs'] if r['code']=='C-FixedKD' and r['seed']==seed);assert data['runs'][-1]['boundary_hashes']['10']==other['boundary_hashes']['10'],'Stage1 relay/static divergence'
            data['status']='complete';data['current']=None;data['finished_unix']=time.time();save(OUT/'summary.json',data);report(data)
        except Exception as e:data['status']='failed';data['error']=str(e);save(OUT/'summary.json',data);raise
if __name__=='__main__':main()
