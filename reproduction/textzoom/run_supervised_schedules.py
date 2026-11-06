"""Ten serial runs, five existing matched E1 controls, development evaluation only."""
import fcntl,json,subprocess,sys,time,statistics,csv
from pathlib import Path
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.paired_comparison import paired_arrays,intervals
OUT=ROOT/'reproduction/results/textzoom/supervised-schedules';RUN=ROOT/'reproduction/runs/textzoom-supervised-schedules'
SEEDS=[42,43,44,123,2024];METHODS=['E1-SW','E1-C']
def local(p):return Path(str(p).replace('/workspace',str(ROOT)))
def train(method,seed,folder,smoke=False):
    cmd=[sys.executable,'-u','-m','reproduction.textzoom.train_supervised_schedule','--method',method,'--seed',str(seed),'--output',str(folder)]
    if smoke:cmd+=['--smoke-steps','3']
    with (ROOT/'logs'/f'{folder.name}-schedule.log').open('a') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
def evaluate_dev(method,seed,folder,kind):
    path=OUT/f'{method}-seed{seed}-{kind}.json';checkpoint=folder/(kind+'.pth')
    if path.exists():assert read(path)['checkpoint_sha256']==sha(checkpoint);return path
    model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval();pred=OUT/f'{method}-seed{seed}-{kind}-dev-predictions.jsonl'
    row=evaluate(model,decode,'dev','lr',pred);del model;torch.cuda.empty_cache()
    save(path,{'experiment':f'{method} · seed{seed} · 无蒸馏调度验证','research_family':method,'seed':seed,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]})
    return path

def dry_run():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_supervised_schedules','-v'],check=True)
    folder=RUN/'diagnostics';baseline=folder/'E1-original';candidate=folder/'E1-identity'
    if not (baseline/'completed.json').exists():
        subprocess.run([sys.executable,'-m','reproduction.textzoom.train','--name','E1-original','--epochs','1','--seed','42','--output',str(baseline),'--smoke-steps','3'],stdout=subprocess.DEVNULL,check=True)
    if not (candidate/'completed.json').exists():train('E1',42,candidate,True)
    a=torch.load(baseline/'last.pth',map_location='cpu',weights_only=False);b=torch.load(candidate/'last.pth',map_location='cpu',weights_only=False)
    assert all(torch.equal(v,b['state_dict'][k]) for k,v in a['state_dict'].items()),'E1 parameter regression'
    for k,r in a['optimizer']['state'].items():
        for n,v in r.items():assert torch.equal(v,b['optimizer']['state'][k][n]) if torch.is_tensor(v) else v==b['optimizer']['state'][k][n]
    # Real encoder/aggregation freeze: verify gradients, weights and buffers, without data inference.
    from reproduction.textzoom.supervised_schedules import configure,state_groups,group
    model,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05)
    audits=[]
    for stage in [1,2,3]:
        configure(model,stage);before=state_groups(model);opt.zero_grad(set_to_none=True)
        model(torch.randn(2,3,32,128,device='cuda')).square().mean().backward();opt.step();after=state_groups(model)
        frozen=['encoder'] if stage==2 else ['encoder','aggregation'] if stage==3 else []
        assert all(before[g]==after[g] for g in frozen)
        assert all(p.grad is None for n,p in model.named_parameters() if group(n) in frozen)
        assert before['head']!=after['head'];audits.append({'stage':stage,'frozen_verified':frozen})
    save(OUT/'dry-run.json',{'status':'passed','three_step_E1_parameters_exact':True,'three_step_E1_optimizer_exact':True,'freeze_checks':audits,'unit_tests':3})

def report(data):
    aggregate=[];lookup={(r['code'],r['seed']):r for r in data['runs']}
    for kind in ['last','best','last5']:
        for code in ['E1']+METHODS:
            rows=[lookup[code,s] for s in SEEDS];r={'code':code,'kind':kind,'n_seeds':5}
            for metric in ['accuracy_percent','cer_percent']:
                vals=[x[kind+'_'+metric] for x in rows];valid=all(v is not None for v in vals)
                r[metric+'_mean']=statistics.mean(vals) if valid else None;r[metric+'_std']=statistics.stdev(vals) if valid else None
            aggregate.append(r)
    contrasts=[]
    for code in METHODS:
        a=[lookup[code,s]['reports']['last'] for s in SEEDS];b=[lookup['E1',s]['reports']['last'] for s in SEEDS]
        r={'candidate':code,'baseline':'E1','seeds':SEEDS,**intervals(*paired_arrays(a,b))}
        r['passed']=r['cer_improvement_pp']>=.3 and r['cer_improved_seeds']>=4;contrasts.append(r)
    result={'status':'complete','aggregate':aggregate,'contrasts':contrasts,'passed_methods':[r['candidate'] for r in contrasts if r['passed']],'decision':'consider_E3B_increment' if any(r['passed'] for r in contrasts) else 'stop_loss_and_schedule_variants','test_evaluated':False}
    save(OUT/'analysis.json',result)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,list(aggregate[0]),lineterminator='\n');w.writeheader();w.writerows(aggregate)
    lines=['# 无蒸馏训练调度 · 五种子开发验证','','所有方法固定30轮3900步，E1已有结果复用。主指标固定Last CER；Best按开发词准选择，仅作补充。','','|方法|Last词准 % ± SD|Last CER % ± SD|','|---|---:|---:|']
    for r in aggregate:
        if r['kind']=='last':lines.append(f"|{r['code']}|{r['accuracy_percent_mean']:.3f} ± {r['accuracy_percent_std']:.3f}|{r['cer_percent_mean']:.3f} ± {r['cer_percent_std']:.3f}|")
    lines+=['','|对比E1|CER改善pp|改善种子|种子+图像95%CI|通过|','|---|---:|---:|---|---|']
    for r in contrasts:lines.append(f"|{r['candidate']}|{r['cer_improvement_pp']:+.3f}|{r['cer_improved_seeds']}/5|{r['crossed_seed_image_ci95']['cer']}|{r['passed']}|")
    lines+=['','E1-SW：前1950步全参数，之后975步冻结编码器，最后975步仅CTC分类层；冻结模块eval，含buffers保持不变，优化器和学习率不重置。','E1-C：alpha=(30-epoch)/29，输入alpha*HR+(1-alpha)*LR，首轮纯HR、末轮纯LR；全参数监督CTC，不含KD，开发评估始终纯LR。','两项独立，不组合。新判据为CER均值改善≥0.3pp且≥4/5种子改善；词准非通过条件。','该门槛是开发筛选而非显著性声明；CI为探索性、无多重比较校正，开发集重复使用且未建模场景聚类。','不根据历史easy/medium/hard测试结果调整本协议。冻结方案是SVTRv2模块映射，不是原检测论文的完整复现。', '', '决策：'+result['decision']]
    (OUT/'无蒸馏调度五种子结果.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result),flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        source=['reproduction/textzoom/train.py','reproduction/textzoom/data.py','reproduction/textzoom/supervised_schedules.py','reproduction/textzoom/train_supervised_schedule.py','reproduction/textzoom/run_supervised_schedules.py','reproduction/textzoom/paired_comparison.py','reproduction/tests/test_supervised_schedules.py']
        protocol={'methods':METHODS,'seeds':SEEDS,'host_gpu':1,'epochs':30,'steps':3900,'train_samples':16522,'dev_samples':837,'init':'official Tiny','teacher':None,'kd':False,'lr':1e-4,'batch_size':128,'SW':'all1950; aggregation+head975; head975; frozen eval incl buffers; optimizer/scheduler unchanged','C':'alpha=(30-epoch)/29; mix normalized paired pixels; one mixed view per original pair; validate LR only','primary':'fixed Last CER mean paired improvement >=0.3pp AND >=4/5 seeds improve; word accuracy secondary','source_sha256':{f:sha(ROOT/f) for f in source},'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'checkpoint_sha256':sha(ROOT/'weights/tiny/best.pth'),'test_evaluated':False}
        pp=OUT/'locked-protocol.json'
        if pp.exists():assert read(pp)==protocol,'Protocol changed'
        else:save(pp,protocol)
        previous=read(ROOT/'reproduction/results/textzoom/fd-five/summary.json');controls=[r for r in previous['runs'] if r['code']=='E1'];assert len(controls)==5
        jobs=[{'code':c,'seed':s,'folder':str(RUN/f'{c}-seed{s}'),'status':'queued'} for s in SEEDS for c in METHODS]
        data={'status':'dry_run','jobs':jobs,'runs':controls,'current':None,'test_evaluated':False,'started_unix':time.time()};save(OUT/'summary.json',data)
        try:
            if not (OUT/'dry-run.json').exists():dry_run()
            for job in jobs:
                folder=local(job['folder']);code,seed=job['code'],job['seed'];data['current']={'code':code,'seed':seed};data['status']='running';job['status']='training';save(OUT/'summary.json',data)
                if not (folder/'completed.json').exists():print('TRAIN',code,seed,flush=True);train(code,seed,folder)
                done=read(folder/'completed.json');cfg=read(folder/'config.json');assert done['global_step']==3900 and done['exposures']==16522*30 and not done['kd_used']
                assert cfg['student_initial_sha256']==read(local(controls[0]['folder'])/'config.json')['student_initial_sha256']
                job['status']='evaluating';save(OUT/'summary.json',data)
                reports={kind:str(evaluate_dev(code,seed,folder,kind)) for kind in ['last','best']};events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()];v=[x for x in events if x['event']=='validation'];assert len(v)==30
                r={'code':code,'seed':seed,'folder':str(folder),'reports':reports,'best_epoch':max(v,key=lambda x:x['metrics']['accuracy'])['epoch'],'steps':3900}
                for kind in ['last','best']:
                    row=read(reports[kind])['rows'][0]
                    for key in ['accuracy','cer']:r[kind+'_'+key+'_percent']=100*row[key]
                for key in ['accuracy','cer']:r['last5_'+key+'_percent']=100*statistics.mean(x['metrics'][key] for x in v[-5:])
                assert r['last_accuracy_percent']==100*v[-1]['metrics']['accuracy'] and r['best_accuracy_percent']==100*max(x['metrics']['accuracy'] for x in v)
                data['runs'].append(r);job['status']='complete';save(OUT/'summary.json',data);print('COLLECTED',code,seed,flush=True)
            data['status']='complete';data['current']=None;data['finished_unix']=time.time();save(OUT/'summary.json',data);report(data)
        except Exception as e:
            data['status']='failed';data['error']=str(e);save(OUT/'summary.json',data);raise
if __name__=='__main__':main()
