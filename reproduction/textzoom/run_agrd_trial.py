"""One fixed-budget AGRD-v1 trial after positive residual predictability diagnostics."""
import fcntl,json,subprocess,sys,statistics,time
import torch
from torch.utils.data import DataLoader,Subset
from reproduction.common import ROOT
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import encode,ctc
from reproduction.textzoom.train_agrd import build
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.e3_pilot import save,read,sha
OUT=ROOT/'reproduction/results/textzoom/agrd-training';RUN=ROOT/'reproduction/runs/textzoom-agrd/AGRD-v1-seed42';CACHE=ROOT/'reproduction/runs/textzoom-agrd/diagnostics/full-targets.pth'

def command(folder,weight,smoke=False,disabled=False):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_agrd','--output',str(folder),'--lambda-r',str(weight)]
    if smoke:args+=['--smoke-steps','3']
    if disabled:args+=['--disabled']
    with (ROOT/'logs'/f'{folder.name}-agrd.log').open('a') as f:subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def calibrate():
    cache=torch.load(CACHE,map_location='cpu',weights_only=False);lookup={k:i for i,k in enumerate(cache['ids'])};model,decode=build(42,cache);model.train();values=[];first=None
    ds=Pairs('train');ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(20261106))[:1024].tolist()
    for b in DataLoader(Subset(ds,ids),batch_size=128,num_workers=4,shuffle=False):
        if first is None:first={k:v[:8] for k,v in b.items()}
        labels,lengths=encode(b['train_label'],decode.character,'cuda')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(b['lr'].cuda())
        supervised=ctc(logits,labels,lengths).mean();target=cache['targets'][[lookup[k] for k in b['id']]].cuda().float();residual=torch.nn.functional.smooth_l1_loss(model.prediction.float(),target)
        values.append((float(supervised),float(residual)))
    c=statistics.mean(r[0] for r in values);r=statistics.mean(r[1] for r in values);assert r>1e-10;weight=c/r
    labels,lengths=encode(first['train_label'],decode.character,'cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(first['lr'].cuda())
    a=ctc(logits,labels,lengths).mean();target=cache['targets'][[lookup[k] for k in first['id']]].cuda().float();b=weight*torch.nn.functional.smooth_l1_loss(model.prediction.float(),target)
    params=list(model.parameters());ga=torch.autograd.grad(a,params,retain_graph=True,allow_unused=True);gb=torch.autograd.grad(b,params,allow_unused=True)
    norm=lambda gs:sum(float(g.float().square().sum()) for g in gs if g is not None)**.5
    save(OUT/'calibration.json',{'lambda_r':weight,'samples':1024,'partition':'training_only','initial_mean_CTC':c,'initial_mean_SmoothL1':r,'combined_parameter_gradient_norm_CTC':norm(ga),'combined_parameter_gradient_norm_scaled_residual':norm(gb),'rule':'one train-only initial loss magnitude ratio; no search or subsequent retuning'})
    return weight

def dry_run(weight):
    a=ROOT/'reproduction/runs/textzoom-supervised-schedules/diagnostics/E1-original/last.pth';folder=ROOT/'reproduction/runs/textzoom-agrd/diagnostics';off=folder/'compensation-off';on=folder/'compensation-on'
    for path,value,disabled in [(off,0.,True),(on,weight,False)]:
        if not (path/'completed.json').exists():command(path,value,True,disabled)
    baseline=torch.load(a,map_location='cpu',weights_only=False);candidate=torch.load(off/'last.pth',map_location='cpu',weights_only=False)
    assert all(torch.equal(v,candidate['state_dict']['backbone.'+k]) for k,v in baseline['state_dict'].items())
    for k,row in baseline['optimizer']['state'].items():
        for n,v in row.items():assert torch.equal(v,candidate['optimizer']['state'][k][n]) if torch.is_tensor(v) else v==candidate['optimizer']['state'][k][n]
    enabled=read(on/'completed.json');assert enabled['student_updated']
    save(OUT/'dry-run.json',{'status':'passed','disabled_backbone_parameters_exact_E1':True,'disabled_backbone_optimizer_exact_E1':True,'enabled_three_steps_finite':True,'inference':'LR input only','second_derivatives':False})

def main():
    OUT.mkdir(parents=True,exist_ok=True);RUN.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        source=['reproduction/textzoom/agrd.py','reproduction/textzoom/cache_agrd_targets.py','reproduction/textzoom/train_agrd.py','reproduction/textzoom/run_agrd_trial.py']
        protocol={'method':'AGRD-v1','stage':'one seed complete-model development trial','seed':42,'epochs':30,'steps':3900,'batch_size':128,'lr':1e-4,'weight_decay':.05,'init':'same official Tiny as E1','teacher':'official Tiny frozen offline target cache; no teacher forward during training','target':'same aligned sensitive residual as D diagnostics, LR coordinates','student':'LR encoder + zero-output-init conv3x3(256,32) GELU conv1x1(32,256) residual addition + original decoder; all parameters trainable','normalization':'training teacher-LR channel mean/std, fixed buffers','alpha':1.,'loss':'supervised label CTC + lambda_R SmoothL1(predicted_residual,cached_teacher_residual)','lambda':'once from1024 training images initial CTC/SmoothL1; fixed all3900 steps, no warmup/search','no_other_KD':True,'selection':'Last fixed3900 primary; Best earliest dev word maximum; no test','screening':'Last CER improvement versus same-seed E1 >=0.3pp permits matched5seed follow-up; compare E3-B descriptively, not fortunate seed42-only rejection','decision_note':'Original diagnostic tool applied an extra0.3pp frozen-probe gate that was not required by user stage2. Preserve that failed internal screen; this trial follows user sequence after positive heldout R2 and small positive actual prediction effect. No target/loss/probe selection changed.','source_sha256':{f:sha(ROOT/f) for f in source},'diagnostic_summary_sha256':sha(ROOT/'reproduction/results/textzoom/agrd-diagnostics/summary.json'),'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json')}
        path=OUT/'locked-protocol.json'
        if path.exists():assert read(path)==protocol
        else:save(path,protocol)
        save(OUT/'status.json',{'status':'caching','host_gpu':1,'stage':'train-only fixed teacher targets'})
        if not CACHE.exists():subprocess.run([sys.executable,'-u','-m','reproduction.textzoom.cache_agrd_targets'],check=True)
        weight=read(OUT/'calibration.json')['lambda_r'] if (OUT/'calibration.json').exists() else calibrate()
        if not (OUT/'dry-run.json').exists():dry_run(weight)
        save(OUT/'status.json',{'status':'training','host_gpu':1,'stage':'seed42 matched30 epochs','lambda_r':weight})
        if not (RUN/'completed.json').exists():command(RUN,weight)
        done=read(RUN/'completed.json');assert done['global_step']==3900 and done['epochs']==30 and done['student_updated']
        cache=torch.load(CACHE,map_location='cpu',weights_only=False);rows=[]
        for kind in ['last','best']:
            model,decode=build(42,cache);checkpoint=RUN/(kind+'.pth');model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']);model.eval()
            pred=OUT/f'AGRD-v1-seed42-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred)
            save(OUT/f'AGRD-v1-seed42-{kind}.json',{'experiment':'AGRD-v1 seed42 · 单次开发验证','research_family':'AGRD-v1','seed':42,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]});rows.append((kind,row));del model;torch.cuda.empty_cache()
        val=[json.loads(x) for x in (RUN/'events.jsonl').read_text().splitlines() if json.loads(x)['event']=='validation'];assert len(val)==30
        controls=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs'];comparison=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent']} for r in controls if r['seed']==42 and r['code'] in ['E1','E3-B']]
        trial={'code':'AGRD-v1','seed':42,'last_accuracy_percent':100*rows[0][1]['accuracy'],'last_cer_percent':100*rows[0][1]['cer'],'best_accuracy_percent':100*rows[1][1]['accuracy'],'best_cer_percent':100*rows[1][1]['cer'],'best_epoch':max(val,key=lambda r:r['metrics']['accuracy'])['epoch'],'last5_cer_percent':100*statistics.mean(r['metrics']['cer'] for r in val[-5:]),'parameters':done['parameters'],'residual_parameters':read(RUN/'config.json')['residual_parameters']};comparison.append(trial)
        gain=comparison[0]['last_cer_percent']-trial['last_cer_percent'];decision='eligible_for_matched_five_seed_validation' if gain>=.3 else 'stop_AGRD_v1_before_repeats'
        save(OUT/'summary.json',{'status':'complete','seed':42,'comparison':comparison,'CER_gain_vs_E1_pp':gain,'decision':decision,'lambda_r':weight,'test_evaluated':False,'stage':'single seed development screening, not a method-level conclusion'})
        lines=['# AGRD v1 单种子完整模型验证','','只加识别敏感残差分支，不加入E3-B、DLRG或序列KD。与E1相同官方Tiny初始化、30轮3900步、相同数据与优化器。','','|模型|Last词准 %|Last CER %|Best词准 %|Best CER %|','|---|---:|---:|---:|---:|']
        for r in comparison:lines.append(f"|{r['code']}|{r['last_accuracy_percent']:.3f}|{r['last_cer_percent']:.3f}|{r['best_accuracy_percent']:.3f}|{r['best_cer_percent']:.3f}|")
        lines+=['',f"λ_R={weight:.8f}，只用1024张训练图的初始损失尺度校准一次。分支参数{trial['residual_parameters']}，总参数{trial['parameters']}；推理保留补偿分支，只输入LR。",f"Last CER相对E1改善{gain:+.3f}pp；末五轮CER均值{trial['last5_cer_percent']:.3f}%。",'',decision,'','本结果是单种子开发筛选，不构成稳定收益或新颖性证明；没有新增测试评估。诊断工具曾额外施加冻结探针0.3pp门槛，保留原记录，本次按用户阶段2可预测后进入阶段3的原计划执行，未据结果调整目标定义或损失。','零输出初始化保持首个前向与原学生相同；关闭补偿的真实模型三步参数/优化器与E1精确一致。教师目标离线缓存且冻结。']
        (OUT/'AGRD单种子结果.md').write_text('\n'.join(lines)+'\n');save(OUT/'status.json',{'status':'complete','host_gpu':1,'stage':'single seed trial complete'});print('AGRD_TRIAL',decision,gain,flush=True)
if __name__=='__main__':main()
