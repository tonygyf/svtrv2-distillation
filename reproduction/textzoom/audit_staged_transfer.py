"""CPU-only completion, fixed-source and paired-stage audit for the C study."""
import hashlib,json,statistics
from pathlib import Path
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import load_cases

OUT=ROOT/'reproduction/results/textzoom/staged-transfer'
SEEDS=[42,43,44,123,2024]
CODES=['C-Sup','C-FixedKD','C-RelayKD']

def local(path):return Path(str(path).replace('/workspace',str(ROOT)))

def state_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    protocol=read(OUT/'locked-protocol.json');summary=read(OUT/'summary.json');analysis=read(OUT/'analysis.json')
    assert summary['status']==analysis['status']=='complete' and not summary['test_evaluated'] and not analysis['test_evaluated']
    assert len(summary['runs'])==15 and all(j['status']=='complete' for j in summary['jobs'])
    assert {(r['code'],r['seed']) for r in summary['runs']}=={(c,s) for c in CODES for s in SEEDS}
    assert all(sha(ROOT/name)==value for name,value in protocol['source_sha256'].items())
    assert sha(OUT/'domain-calibration.json')==protocol['domain_calibration_sha256']
    assert sha(ROOT/'weights/tiny/best.pth')==protocol['checkpoint_sha256']
    assert sha(ROOT/'reproduction/results/textzoom/data-audit.json')==protocol['data_audit_sha256']
    initial=read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    stage_events={};stage_rows=[];checks=[]
    for row in summary['runs']:
        code,seed=row['code'],row['seed'];folder=local(row['folder']);done=read(folder/'completed.json')
        state=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
        assert state['global_step']==3900 and state['epoch']==30 and state['exposures']==495660
        assert state['config']['student_initial_sha256']==initial and len(state['optimizer']['state'])==174
        assert all(int(v['step'])==3900 for v in state['optimizer']['state'].values())
        assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
        assert all(torch.isfinite(v).all() for values in state['optimizer']['state'].values() for v in values.values() if torch.is_tensor(v))
        assert state_hash(state['state_dict'])==done['boundary_hashes']['30']
        assert sum(v.numel() for v in state['state_dict'].values())>=5128255
        assert done['parameters']==5128255 and done['teacher_unchanged_within_each_stage']
        history=done['teacher_history'];assert [r['created_at_step'] for r in history]==[0,1300,2600]
        if code=='C-Sup':assert state['teacher_state_dict'] is None and all(r['teacher_state_sha256'] is None for r in history)
        else:
            assert state_hash(state['teacher_state_dict'])==state['teacher_hash']==history[-1]['teacher_state_sha256']
            assert history[0]['teacher_state_sha256']==initial
            assert [r['teacher_input_level'] for r in history]==([0,0,0] if code=='C-FixedKD' else [0,1,2])
            if code=='C-FixedKD':assert len({r['teacher_state_sha256'] for r in history})==1
            else:assert [r['teacher_state_sha256'] for r in history[1:]]==[done['boundary_hashes'][e] for e in ['10','20']]
        events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
        training=[r for r in events if r['event']=='train'];validation=[r for r in events if r['event']=='validation']
        assert [r['step'] for r in training]==list(range(10,3901,10)) and [r['epoch'] for r in validation]==list(range(1,31))
        assert all(r['student_level']==r['stage']==(r['epoch']-1)//10+1 for r in training)
        assert all(r['kd_loss']==0 for r in training) if code=='C-Sup' else any(r['kd_loss']>0 for r in training)
        stage_events[code,seed]=[{k:r[k] for k in ['step','ctc_loss','kd_loss','loss','lr','grad_norm']} for r in training if r['step']<=1300]
        best=max(validation,key=lambda r:r['metrics']['accuracy']);assert best['epoch']==row['best_epoch']
        for kind,reference in [('last',validation[-1]),('best',best)]:
            report=local(row['reports'][kind]);metadata=read(report);cases=load_cases(report)
            assert metadata['checkpoint_sha256']==sha(folder/(kind+'.pth')) and len(cases)==837
            assert metadata['evaluation_split']=='development_only'
            for key in ['cer','accuracy']:assert metadata['rows'][0][key]==reference['metrics'][key]
        for epoch in [10,20,30]:
            r=validation[epoch-1];stage_rows.append({'code':code,'seed':seed,'stage':epoch//10,'step':r['step'],'dev_LR_accuracy_percent':100*r['metrics']['accuracy'],'dev_LR_CER_percent':100*r['metrics']['cer']})
        checks.append({'code':code,'seed':seed,'optimizer_parameter_tensors':174,'optimizer_steps':3900,'exposures':495660,'finite_state':True,'teacher_snapshot_sources_checked':True})
        del state
    identities=[]
    lookup={(r['code'],r['seed']):r for r in summary['runs']}
    for seed in SEEDS:
        assert stage_events['C-FixedKD',seed]==stage_events['C-RelayKD',seed]
        assert lookup['C-FixedKD',seed]['boundary_hashes']['10']==lookup['C-RelayKD',seed]['boundary_hashes']['10']
        identities.append({'seed':seed,'stage1_training_events_exact':True,'stage1_state_hash_exact':True})
    stage_aggregate=[]
    for code in CODES:
        for stage in [1,2,3]:
            values=[r['dev_LR_CER_percent'] for r in stage_rows if r['code']==code and r['stage']==stage]
            stage_aggregate.append({'code':code,'stage':stage,'n':len(values),'dev_LR_CER_mean':statistics.mean(values),'dev_LR_CER_std':statistics.stdev(values)})
    save(OUT/'completion-audit.json',{'status':'passed','frozen_sources_match':True,'initialization':initial,'runs':checks,'stage1_identity':identities,'teacher_frozen_within_stages':'asserted during training and recorded; final state hash independently rechecked','all_evaluation_development_only':True,'new_test_inference':False,'stage_end_rows':stage_rows,'stage_end_aggregate':stage_aggregate})
    path=OUT/'C阶段迁移五种子结果.md';text=path.read_text();marker='\n## 完成审计与阶段变化\n'
    if marker not in text:
        lines=[marker,'15次运行均完成30轮3900步，174个学生参数张量均有3900步优化状态；初始化、参数有限性、评估检查点哈希、Best/Last开发成绩均通过核对。5/5配对种子的第一阶段日志及完整参数哈希一致。教师阶段来源与最终冻结状态核对通过。','','下表始终评估真实LR开发图，均值±种子SD；只描述训练过程，不作为额外选模依据。','','|方法|Q1结束 CER %|Q2结束 CER %|真实LR结束 CER %|','|---|---:|---:|---:|']
        for code in CODES:
            rows=[r for r in stage_aggregate if r['code']==code]
            lines.append('|'+code+'|'+'|'.join(f"{r['dev_LR_CER_mean']:.3f} ± {r['dev_LR_CER_std']:.3f}" for r in rows)+'|')
        lines+=['','本轮检验的是固定总预算内，用两段合成中间域替换前20轮真实LR训练的整体策略。E1拥有30轮真实LR暴露，三组C拥有最后10轮真实LR暴露；同课程控制之间的暴露一致。没有检验额外增加预训练预算、再完成整段LR微调的其他方案。','达到预设开发筛选条件，仍需独立确认。' if analysis['decision']=='eligible_for_independent_confirmation' else '本次三阶段配置未满足预设开发收益条件。不能据此断言所有阶段迁移无效，更不能将结果解释为输入信息不可恢复的证明。','未新增测试集推理；开发集已反复使用，本报告不构成独立泛化或确认性结论。']
        path.write_text(text+'\n'.join(lines)+'\n')
    print('C_AUDIT passed: 15 complete runs; fixed sources,3900 steps,174 tensors,5 exact stage1 pairs; dev only',flush=True)
if __name__=='__main__':main()
