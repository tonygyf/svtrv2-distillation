"""D stages1/2: frozen OCR diagnostics then train-only residual probes; no test access."""
import csv,fcntl,json,math,statistics,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.train import digest,encode,ctc
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.agrd import local_match,transport,sensitivity,ResidualProbe,raw_logits
OUT=ROOT/'reproduction/results/textzoom/agrd-diagnostics'
CACHE=ROOT/'reproduction/runs/textzoom-agrd/diagnostics'
STUDENT=ROOT/'reproduction/runs/textzoom/E1-lrft/last.pth'
TEACHER=ROOT/'weights/tiny/best.pth'

def cases(logits,words):
    return [{'correct':int(normalize(p)==normalize(g)),'errors':Levenshtein.distance(normalize(p),normalize(g)),'characters':len(normalize(g)),'prediction':p} for p,g in zip(decode_logits(logits,CHARS),words)]
def aggregate(rows):
    return {'samples':len(rows),'accuracy_percent':100*sum(r['correct'] for r in rows)/len(rows),'cer_percent':100*sum(r['errors'] for r in rows)/sum(r['characters'] for r in rows)}
def image_ci(values,seed=20261106):
    a=np.asarray(values,float);rng=np.random.default_rng(seed);means=[]
    for _ in range(100):means.extend(a[rng.integers(len(a),size=(100,len(a)))].mean(1).tolist())
    return np.quantile(means,[.025,.975]).tolist()

def extract(teacher,student,partition,indices):
    dataset=Pairs(partition);chosen=Subset(dataset,indices) if indices is not None else dataset
    cache_path=CACHE/(partition+'.pth');result_path=OUT/(partition+'-diagnostic.json')
    if cache_path.exists() and result_path.exists():return
    loader=DataLoader(chosen,batch_size=32,num_workers=4,shuffle=False);store={k:[] for k in ['student','teacher_lr','raw','aligned','sensitive','mask']};ids=[];words=[];labels_all=[];metrics={};alignment=[];samples=[]
    for batch_index,b in enumerate(loader):
        with torch.no_grad():
            lr=b['lr'].cuda();hr=b['hr'].cuda();fl=teacher.encoder(lr);fh=teacher.encoder(hr);fs=student.encoder(lr)
        assert fh.shape==fl.shape==fs.shape and fh.shape[1:]==(256,4,32)
        labels,lengths=encode(b['train_label'],CHARS,'cuda');leaf=fh.detach().requires_grad_(True)
        hl=raw_logits(teacher.decoder,leaf);logp=-(ctc(hl,labels,lengths)*lengths).sum()
        grad=torch.autograd.grad(logp,leaf,create_graph=False)[0];mask=sensitivity(grad)
        aligned,index,offset=local_match(fl,fh);aligned_mask=transport(mask,index);r=aligned-fl;raw=fh-fl;target=aligned_mask*r
        # Pair-shuffle is a diagnostic negative control; it is never an inference input.
        shuffled=fh.roll(1,0);fake,_,_=local_match(fl,shuffled)
        _,reverse,_=local_match(fh,fl);base=torch.arange(128,device=lr.device)[None].expand(len(lr),-1)
        mutual=reverse.gather(1,index)==base
        variants={'teacher_hr':hl.detach()}
        with torch.no_grad():
            for name,feature in [('teacher_lr',fl),('teacher_raw_oracle',fl+raw),('teacher_aligned_oracle',fl+r),('teacher_sensitive_oracle',fl+target),('teacher_shuffled_oracle',fake)]:variants[name]=raw_logits(teacher.decoder,feature)
            for name,feature in [('student_lr',fs),('student_raw_oracle',fs+raw),('student_aligned_oracle',fs+r),('student_sensitive_oracle',fs+target)]:variants[name]=raw_logits(student.decoder,feature)
        batch_cases={name:cases(value,b['word']) for name,value in variants.items()}
        for name,rows in batch_cases.items():metrics.setdefault(name,[]).extend(rows)
        flat=lambda x:x.detach().float().flatten(1)
        for i,key in enumerate(b['id']):
            raw_mse=float(raw[i].square().mean());aligned_mse=float(r[i].square().mean());fake_mse=float((fake[i]-fl[i]).square().mean())
            alignment.append({'sample_id':key,'raw_mse':raw_mse,'aligned_mse':aligned_mse,'shuffled_aligned_mse':fake_mse,'nonidentity_fraction':float((offset[i]!=0).any(-1).float().mean()),'mutual_fraction':float(mutual[i].float().mean()),'mean_abs_dx':float(offset[i,:,1].abs().float().mean()),'mean_abs_dy':float(offset[i,:,0].abs().float().mean()),'sensitivity_mean':float(mask[i].mean()),'sensitive_target_rms':float(target[i].square().mean().sqrt()),'gradient_dot_raw':float((grad[i]*raw[i]).sum()),'gradient_dot_aligned':float((grad[i]*r[i]).sum())})
        values={'student':fs,'teacher_lr':fl,'raw':raw,'aligned':r,'sensitive':target,'mask':aligned_mask}
        for key,value in values.items():store[key].append(value.detach().half().cpu())
        if partition=='dev' and not samples:
            for i in range(min(6,len(lr))):samples.append({'id':b['id'][i],'word':b['word'][i],'lr':lr[i].cpu(),'hr':hr[i].cpu(),'mask':aligned_mask[i].mean(0).cpu(),'raw_norm':raw[i].square().mean(0).sqrt().cpu(),'aligned_norm':r[i].square().mean(0).sqrt().cpu(),'dx':offset[i,:,1].reshape(4,32).cpu()})
        ids+=b['id'];words+=b['word'];labels_all+=b['train_label']
        print('EXTRACT',partition,batch_index+1,len(ids),flush=True)
    data={k:torch.cat(v) for k,v in store.items()};data.update(ids=ids,words=words,labels=labels_all)
    tmp=cache_path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(cache_path)
    save(result_path,{'status':'complete','partition':partition,'sample_ids':ids,'samples':len(ids),'metrics':{k:aggregate(v) for k,v in metrics.items()},'cases':metrics,'alignment':alignment,'cache_sha256':sha(cache_path)})
    if samples:torch.save(samples,CACHE/'fixed-dev-examples.pth')

def evaluate_features(decoder,features,words):
    result=[]
    with torch.no_grad():
        for start in range(0,len(features),64):result+=cases(raw_logits(decoder,features[start:start+64]),words[start:start+64])
    return result

def score_probe(pred,target,train_mean):
    pred,target=pred.float(),target.float();error=(pred-target).square().flatten(1).mean(1);baseline=(target-train_mean).square().flatten(1).mean(1)
    variance=(target-target.mean(0,keepdim=True)).square().sum()
    x,y=pred.flatten(),target.flatten();corr=((x-x.mean())*(y-y.mean())).mean()/((x-x.mean()).square().mean().sqrt()*(y-y.mean()).square().mean().sqrt()).clamp_min(1e-12)
    return {'r2':float(1-error.sum()*pred[0].numel()/variance.clamp_min(1e-12)),'pearson':float(corr),'mse':float(error.mean()),'zero_mse':float(target.square().mean()),'train_mean_mse':float(baseline.mean()),'skill_vs_train_mean':float(1-error.mean()/baseline.mean().clamp_min(1e-12)),'per_image_mse_advantage':(baseline-error).cpu().tolist(),'mse_advantage_ci95':image_ci((baseline-error).cpu().numpy())}

def probes(teacher,student):
    train=torch.load(CACHE/'train.pth',map_location='cpu',weights_only=False);dev=torch.load(CACHE/'dev.pth',map_location='cpu',weights_only=False)
    assert not set(train['ids'])&set(dev['ids'])
    x=train['student'].float().cuda();v=dev['student'].float().cuda();mean=x.mean((0,2,3),keepdim=True);scale=x.std((0,2,3),keepdim=True).clamp_min(1e-4);x=(x-mean)/scale;v=(v-mean)/scale
    # Linear probe is local and low capacity; the nonlinear probe tests one fixed richer predictor.
    z=x.permute(0,2,3,1).reshape(-1,256);z=torch.cat([z,torch.ones(len(z),1,device=z.device)],1)
    q=v.permute(0,2,3,1).reshape(-1,256);q=torch.cat([q,torch.ones(len(q),1,device=q.device)],1)
    gram=z.T@z/len(z);reg=torch.eye(257,device=z.device)*1e-3;reg[-1,-1]=0
    rows=[];probe_predictions={}
    for kind in ['raw','aligned','sensitive']:
        y=train[kind].float().cuda();target=dev[kind].float().cuda();training_mean=y.mean(0,keepdim=True);yscale=y.square().mean().sqrt().clamp_min(1e-6)
        output=OUT/f'probe-{kind}.json'
        if output.exists():rows+=read(output)['rows'];continue
        yt=y.permute(0,2,3,1).reshape(-1,256);weights=torch.linalg.solve(gram+reg,z.T@yt/len(z));linear=(q@weights).reshape(len(v),4,32,256).permute(0,3,1,2).contiguous()
        # Broken pairing keeps the LR component, exposing trivial residual predictability.
        # Raw residual = HR-LR; shuffle HR only, not the whole residual or the LR component.
        hr_train=train['raw'].float().cuda()+train['teacher_lr'].float().cuda()
        null_y=hr_train.roll(1,0)-train['teacher_lr'].float().cuda()
        null_w=torch.linalg.solve(gram+reg,z.T@null_y.permute(0,2,3,1).reshape(-1,256)/len(z))
        null_pred=(q@null_w).reshape(len(v),4,32,256).permute(0,3,1,2).contiguous()
        seed_everything(20261106);probe=ResidualProbe().cuda();opt=torch.optim.AdamW(probe.parameters(),lr=1e-3,weight_decay=1e-4);history=[]
        for epoch in range(1,21):
            order=torch.randperm(len(x),generator=torch.Generator().manual_seed(20261106+epoch));total=0.
            for ids in order.split(64):
                ids=ids.cuda();opt.zero_grad(set_to_none=True);loss=(probe(x[ids])-y[ids]/yscale).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(ids)
            history.append({'epoch':epoch,'mse_normalized':total/len(x)});print('PROBE',kind,epoch,history[-1]['mse_normalized'],flush=True)
        with torch.no_grad():nonlinear=torch.cat([probe(chunk)*yscale for chunk in v.split(64)])
        torch.save({'state_dict':probe.state_dict(),'feature_mean':mean.cpu(),'feature_scale':scale.cpu(),'target_scale':yscale.cpu(),'target':kind,'epochs':20,'training_ids_sha256':__import__('hashlib').sha256('\n'.join(train['ids']).encode()).hexdigest()},CACHE/f'probe-{kind}.pth')
        local_rows=[]
        for name,pred in [('ridge1x1',linear),('conv3x3',nonlinear)]+([('shuffled_HR_ridge_control',null_pred)] if kind=='raw' else []):
            score=score_probe(pred,target,training_mean)
            teacher_cases=evaluate_features(teacher.decoder,dev['teacher_lr'].float().cuda()+pred,dev['words'])
            student_cases=evaluate_features(student.decoder,dev['student'].float().cuda()+pred,dev['words'])
            item={'target':kind,'probe':name,**score,'teacher_compensated':aggregate(teacher_cases),'student_compensated':aggregate(student_cases),'teacher_cases':teacher_cases,'student_cases':student_cases}
            local_rows.append(item)
        save(output,{'rows':local_rows,'train_history':history});rows+=local_rows
        del y,target,probe,opt,linear,nonlinear
    save(OUT/'probe-summary.json',{'status':'complete','fit_samples':len(train['ids']),'dev_samples':len(dev['ids']),'rows':rows,'OCR_models_frozen':True,'probe_input':'student LR features only; no HR, GT or teacher input at prediction time'})

def summarize():
    train=read(OUT/'train-diagnostic.json');dev=read(OUT/'dev-diagnostic.json');probe=read(OUT/'probe-summary.json')
    fit=next(r for r in probe['rows'] if r['target']=='sensitive' and r['probe']=='conv3x3')
    baseline=dev['metrics']['student_lr']['cer_percent'];oracle=dev['metrics']['student_sensitive_oracle']['cer_percent'];predicted=fit['student_compensated']['cer_percent']
    # Development screening only, fixed before any results; failure only closes this representation/probe setup.
    criteria={'oracle_student_CER_improvement_at_least_point3':baseline-oracle>=.3,'heldout_R2_positive':fit['r2']>0,'MSE_beats_train_mean_with_positive_image_CI':fit['mse_advantage_ci95'][0]>0,'predicted_student_CER_improvement_at_least_point3':baseline-predicted>=.3}
    passed=all(criteria.values());result={'status':'complete','stage':'D diagnostic and residual predictability only','criteria':criteria,'decision':'eligible_for_one_seed_AGRD_training' if passed else 'stop_current_target_before_full_training','student_baseline_CER':baseline,'oracle_sensitive_CER':oracle,'predicted_sensitive_CER':predicted,'train_samples':2048,'dev_samples':837,'test_evaluated':False,'probe_models_trained':6,'full_OCR_training_started':False,'teacher_student_frozen':True}
    save(OUT/'summary.json',result)
    lines=['# D / AGRD：空间残差诊断与可预测性测试','','训练/开发图分离，未读取测试图。Teacher为官方Tiny，Student为冻结的E1 seed42 Last。只训练小型残差探针，没有进行端到端OCR训练。','','## 固定定义','','LR网格为锚点；半径1行/2列的余弦最近邻将HR特征传到LR网格。该匹配是启发式对应，不是已证实真实几何对齐。','M=abs(∂logP_CTC(GT|HR)/∂F_HR)/(abs梯度+每图平均abs梯度+eps)，detach后随HR特征传输到LR网格；只是一阶识别敏感度，不是已证明的字形掩码。','raw=FHR−FLR；aligned=warp(FHR)−FLR；sensitive=warp(M)×aligned。输出均在LR坐标。','oracle在开发图上使用HR及GT生成目标，只用于诊断，不能当成可部署成绩；真正预测补偿仅输入学生LR特征。','','## 冻结模型的诊断','','|变体|词准 %|CER %|','|---|---:|---:|']
    for k,v in dev['metrics'].items():lines.append(f"|{k}|{v['accuracy_percent']:.3f}|{v['cer_percent']:.3f}|")
    align=dev['alignment'];lines+=['',f"逐图均值：raw MSE={statistics.mean(r['raw_mse'] for r in align):.6f}；aligned MSE={statistics.mean(r['aligned_mse'] for r in align):.6f}；打乱HR配对后局部匹配 MSE={statistics.mean(r['shuffled_aligned_mse'] for r in align):.6f}。",f"非同坐标匹配比例={statistics.mean(r['nonidentity_fraction'] for r in align):.3f}；互相最近邻比例={statistics.mean(r['mutual_fraction'] for r in align):.3f}。",'最近邻按定义可以降低特征差异；残差能量减少不等于几何错位被纠正，打乱配对与识别变化用于限制该解释。','','## 独立图像上的预测','','训练集固定2048张，开发集全部837张。线性1×1岭回归固定正则1e-3；3×3→32→1×1小卷积探针固定20轮，不按开发集选轮或超参数。只训练探针，OCR两端冻结。','','|目标|探针|R²|Pearson|均值预测MSE优势95%CI|补偿后Student CER|','|---|---|---|---|---|']
    for r in probe['rows']:lines.append(f"|{r['target']}|{r['probe']}|{r['r2']:.4f}|{r['pearson']:.4f}|{r['mse_advantage_ci95']}|{r['student_compensated']['cer_percent']:.3f}|")
    lines+=['','R²采用开发集每个固定坐标的目标均值作分母，仅用于评分；另报训练均值预测基线，探针拟合未使用开发样本。CI以图像为重采样单位，10000次；开发集复用且没有场景聚类处理。','残差中包含−FLR，因此R²为正可能来自可见LR成分；打乱HR的raw对照保留此项，不可把高相关本身解释为恢复了HR信息。','','## 决定','',result['decision'],json.dumps(criteria,ensure_ascii=False), '只有sensitive非线性探针同时通过oracle效用、正R²、优于训练均值及预测后CER改善≥0.3pp才进入单种子完整训练。此门槛只用于当前开发筛选。','线性或小卷积失败不证明残差在理论上不可预测；直接注入旧Student还受跨网络特征基底兼容性限制。本结论只关闭/保留本次定义。','E保留为理论备选，F未启动。历史E1/E3-B五种子作为基线，不将本轮探针分数混成完整AGRD训练结果。']
    (OUT/'D阶段诊断报告.md').write_text('\n'.join(lines)+'\n')
    print('D_RESULT',json.dumps(result),flush=True)

def main():
    global CHARS
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);seed_everything(20261106)
        sources=['reproduction/textzoom/agrd.py','reproduction/textzoom/run_agrd_diagnostics.py','reproduction/tests/test_agrd.py']
        protocol={'stage':'D diagnostics1+probe2 only','teacher':str(TEACHER),'teacher_sha256':sha(TEACHER),'student':str(STUDENT),'student_sha256':sha(STUDENT),'fit_images':2048,'fit_selection_seed':20261106,'dev_images':837,'matching':'hard local cosine HR→LR, dy±1 dx±2; distance tie preference1e-6; no learned alignment','sensitivity':'abs(logP_CTC(GT) feature gradient)/(abs gradient+per-image mean abs gradient+eps); detached','probe':'ridge1x1 lambda1e-3; nonlinear3x3 256→32 GELU 1x1→256;20 epochs AdamW1e-3 wd1e-4 bs64; fixed last; no validation tuning','full_training_gate':'sensitive conv: oracle student CER gain>=0.3pp AND heldout R2>0 AND paired image MSE advantage95%CI lower>0 AND predicted student CER gain>=0.3pp','test_evaluated':False,'source_sha256':{f:sha(ROOT/f) for f in sources},'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json')}
        p=OUT/'locked-protocol.json'
        if p.exists():assert read(p)==protocol,'Protocol changed'
        else:save(p,protocol)
        import subprocess,sys
        subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_agrd','-v'],check=True)
        save(OUT/'status.json',{'status':'extracting','host_gpu':1,'stage':'frozen diagnostics'})
        teacher,_,decode=ctc_model('tiny',TEACHER);student,_,_=ctc_model('tiny',STUDENT);CHARS=decode.character
        teacher=teacher.cuda().eval().requires_grad_(False);student=student.cuda().eval().requires_grad_(False)
        assert not teacher.use_transform and not student.use_transform
        before=[digest(teacher),digest(student)]
        indices=torch.randperm(len(Pairs('train')),generator=torch.Generator().manual_seed(20261106))[:2048].tolist()
        extract(teacher,student,'train',indices);extract(teacher,student,'dev',None)
        dev=read(OUT/'dev-diagnostic.json');assert abs(dev['metrics']['student_lr']['cer_percent']-20.474087845689056)<1e-9,'E1 dev regression failed'
        save(OUT/'status.json',{'status':'probe_training','host_gpu':1,'stage':'frozen feature residual probes'})
        probes(teacher,student)
        assert before==[digest(teacher),digest(student)] and all(p.grad is None for m in [teacher,student] for p in m.parameters())
        save(OUT/'frozen-audit.json',{'status':'passed','teacher_sha256':before[0],'student_sha256':before[1],'OCR_parameters_updated':False,'second_derivatives_used':False,'dev_regression_matches_E1':True,'test_inference':False})
        summarize();save(OUT/'status.json',{'status':'complete','host_gpu':1,'stage':'diagnostics and probes complete'})
if __name__=='__main__':main()
