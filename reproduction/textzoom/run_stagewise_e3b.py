"""One requested seed42 E6 check: unchanged E3-B loss, fixed HR teacher, HR/MR/LR."""
import fcntl,json,subprocess,sys,statistics
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.run_staged_transfer import equivalent
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.paired_comparison import paired_arrays,intervals
OUT=ROOT/'reproduction/results/textzoom/stagewise-e3b';RUN=ROOT/'reproduction/runs/textzoom-stagewise-e3b'
def local(p):return ROOT/str(p).removeprefix('/workspace/').removeprefix(str(ROOT)+'/')
def train(folder,smoke=False):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_stagewise_e3b','--name','E6-Stagewise','--seed','42','--epochs','1' if smoke else '30','--teacher',str(ROOT/'weights/tiny/best.pth'),'--weight-mode','confidence','--initial-predictions',str(ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl'),'--output',str(folder)]
    if smoke:args+=['--direct','--smoke-steps','3']
    with (ROOT/'logs'/('E6-smoke.log' if smoke else 'E6-Stagewise-seed42.log')).open('a') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        calibration=read(ROOT/'reproduction/results/textzoom/staged-transfer/domain-calibration.json');r=calibration['all_rows'];mid=(r[0]['mean_label_CTC']+r[1]['mean_label_CTC'])/2
        selected=min((x for x in r if x['size']),key=lambda x:abs(x['mean_label_CTC']-mid));assert selected['size']==[6,24]
        files=['train.py','reliability.py','stagewise_e3b.py','train_stagewise_e3b.py','run_stagewise_e3b.py'];protocol={'method':'E6-Stagewise','seed':42,'epochs':30,'steps':3900,'course':'HR10 -> MR6x24 down/up10 -> actualLR10','MR_selection':'closest existing training-only teacher CTC to midpoint HR/LR, no dev search','MR_preflight':selected,'teacher':'official Tiny, fixed HR input, frozen throughout','loss':'exact E3-B confidence-weighted K4 MC CTC transcript CE + GT CTC; warmup130; no frame KL/character loss','optimizer':'unchanged AdamW1e-4 wd.05 cosine3900 bf16 clip5; no stage reset','primary':'fixedLast dev CER, seed42 screening only','test_evaluated':False,'source_sha256':{n:sha(ROOT/'reproduction/textzoom'/n) for n in files}}
        if (OUT/'locked-protocol.json').exists():assert read(OUT/'locked-protocol.json')==protocol
        else:save(OUT/'locked-protocol.json',protocol)
        save(OUT/'status.json',{'status':'checking','host_gpu':1,'formal_new_runs':1})
        try:
            subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_stagewise_e3b','-v'],check=True)
            smoke=RUN/'diagnostics/direct-E3B'
            if not (smoke/'completed.json').exists():train(smoke,True)
            equivalent(ROOT/'reproduction/runs/textzoom-dlrg/diagnostics/E3B-baseline/last.pth',smoke/'last.pth');save(OUT/'dry-run.json',{'status':'passed','domain_tests':2,'direct_LR_three_steps_exact_E3B_parameters_and_optimizer':True})
            folder=RUN/'E6-Stagewise-seed42';save(OUT/'status.json',{'status':'training','host_gpu':1,'formal_new_runs':1})
            if not (folder/'completed.json').exists():train(folder)
            save(OUT/'status.json',{'status':'evaluating','host_gpu':1,'formal_new_runs':1})
            d=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);assert d['global_step']==3900 and d['epoch']==30 and len(d['optimizer']['state'])==174 and all(int(x['step'])==3900 for x in d['optimizer']['state'].values())
            done=read(folder/'completed.json');assert done['teacher_unchanged'] and all(torch.isfinite(x).all() for x in d['state_dict'].values());del d
            reports={}
            for kind in ['last','best']:
                checkpoint=folder/(kind+'.pth');model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval();pred=OUT/f'E6-seed42-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred);del model;torch.cuda.empty_cache()
                report=OUT/f'E6-seed42-{kind}.json';save(report,{'experiment':'E6固定HR教师·E3-B原损失·HR/MR/LR','seed':42,'checkpoint_kind':kind,'checkpoint_sha256':sha(checkpoint),'checkpoint':str(checkpoint),'evaluation_split':'development_only','input_protocol':'RGB bicubic 32x128 [-1,1]','rows':[row],'predictions_glob':pred.name});reports[kind]=str(report)
            controls=[x for x in read(ROOT/'reproduction/results/textzoom/fd-five/summary.json')['runs'] if x['code'] in ['E1','E3-B'] and x['seed']==42]
            values=[{'code':x['code'],'word_accuracy_percent':x['last_accuracy_percent'],'CER_percent':x['last_cer_percent']} for x in controls];last=read(local(reports['last']))['rows'][0];values.append({'code':'E6-Stagewise','word_accuracy_percent':100*last['accuracy'],'CER_percent':100*last['cer']})
            comparisons=[{'candidate':'E6-Stagewise','baseline':x['code'],**intervals(*paired_arrays([reports['last']],[x['reports']['last']]))} for x in controls]
            events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()];v=[x for x in events if x['event']=='validation'];assert len(v)==30 and v[-1]['metrics']['cer']==last['cer']
            best=max(v,key=lambda x:x['metrics']['accuracy']);assert read(local(reports['best']))['rows'][0]['accuracy']==best['metrics']['accuracy']
            result={'status':'complete','seed':42,'formal_new_runs':1,'steps':3900,'rows':values,'reports':reports,'comparisons':comparisons,'best_epoch':best['epoch'],'last5_CER_percent':100*statistics.mean(x['metrics']['cer'] for x in v[-5:]),'teacher_frozen':True,'optimizer_tensors':174,'source_hashes_match':all(sha(ROOT/'reproduction/textzoom'/n)==h for n,h in protocol['source_sha256'].items()),'test_evaluated':False,'scope':'single-seed development check; no method selection or generalization claim'};assert result['source_hashes_match'];save(OUT/'summary.json',result)
            lines=['# E6：固定HR教师与原E3-B损失的Stage-wise单种子检查','','新增1次正式训练，seed42、30轮3900步。HR/MR/LR各10轮，MR由已有训练集预检最接近难度中点的6×24确定。教师固定看HR，损失及优化器完全沿用E3-B。','','|方法|Last词准 %|Last CER %|','|---|---:|---:|']
            for x in values:lines.append(f"|{x['code']}|{x['word_accuracy_percent']:.3f}|{x['CER_percent']:.3f}|")
            lines+=['','关闭课程后三步参数及优化器精确复现原E3-B；Teacher冻结、174个参数张量3900步、开发Best选择与固定Last核对通过。','单种子仅为开发检查，不据此判定方法整体优劣；没有新增测试集推理。']
            (OUT/'E6单种子检查.md').write_text('\n'.join(lines)+'\n');save(OUT/'status.json',{'status':'complete','host_gpu':1,'formal_new_runs':1});print('E6_RESULT',values,flush=True)
        except Exception as e:save(OUT/'status.json',{'status':'failed','error':str(e)});raise
if __name__=='__main__':main()
