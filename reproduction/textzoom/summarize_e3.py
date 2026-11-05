"""Audit and report the development-only pilot; never selects a test checkpoint."""
import csv,hashlib,json,math,statistics
from pathlib import Path
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.train import digest
OUT=ROOT/'reproduction/results/textzoom/e3'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def confidence_diagnostics():
    path=ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl'
    rows=[json.loads(line) for line in path.open()]
    groups={};bins=[]
    for correct in [True,False]:
        values=[r['teacher_confidence'] for r in rows if r['teacher_correct']==correct]
        groups['teacher_correct' if correct else 'teacher_wrong']={'samples':len(values),'mean':statistics.mean(values),'median':statistics.median(values),'score_at_least_0_9':sum(v>=.9 for v in values)}
    for low,high in [(0,.5),(.5,.8),(.8,.9),(.9,.95),(.95,1.000001)]:
        subset=[r for r in rows if low<=r['teacher_confidence']<high]
        bins.append({'low':low,'high':min(1.,high),'samples':len(subset),'teacher_correct':sum(r['teacher_correct'] for r in subset),'wrong_teacher_initial_student_correct':sum(not r['teacher_correct'] and r['initial_student_correct'] for r in subset)})
    assert sum(r['samples'] for r in bins)==16522
    result={'score_definition':'length-normalized CTC probability of greedy transcript; not calibrated P(word correct)','bins_are_diagnostic_only':True,'groups':groups,'bins':bins}
    path=OUT/'confidence-diagnostics.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
    return groups

def main():
    summary=read(OUT/'pilot-summary.json');protocol=read(OUT/'locked-pilot.json');assert summary['status']=='complete' and summary['test_evaluated'] is False
    assert all(sha(ROOT/name)==value for name,value in protocol['source_sha256'].items())
    initial,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');initial_hash=digest(initial);audit=[]
    for code,mode in [('E3-A','correct'),('E3-B','confidence')]:
        folder=ROOT/'reproduction/runs/textzoom-e3'/code;cfg=read(folder/'config.json');done=read(folder/'completed.json');events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()];train=[e for e in events if e['event']=='train'];val=[e for e in events if e['event']=='validation'];rel=[e for e in events if e['event']=='reliability']
        assert cfg['seed']==42 and cfg['epochs']==30 and cfg['batch_size']==128 and cfg['lr']==1e-4 and cfg['samples']==4 and cfg['kd_weight']==1 and cfg['weight_mode']==mode
        assert cfg['student_initial_sha256']==cfg['teacher_state_sha256']==initial_hash and done['teacher_unchanged'] and done['global_step']==3900 and not done['smoke']
        assert [r['step'] for r in train]==list(range(10,3901,10)) and len(val)==len(rel)==30
        assert all(e['samples']==16522 for e in rel)
        assert all(math.isfinite(e[k]) for e in train for k in ['loss','ctc_loss','kd_loss','raw_kd_loss','grad_norm'])
        residual=max(abs(e['loss']-e['ctc_loss']-min(1,e['step']/130)*e['kd_loss']) for e in train);assert residual<2e-6
        selected=max(val,key=lambda e:e['metrics']['accuracy']);checkpoints={}
        for kind in ['best','last']:
            path=folder/(kind+'.pth');state=torch.load(path,map_location='cpu',weights_only=False);report=read(OUT/f'{code}-{kind}.json');epoch=selected['epoch'] if kind=='best' else 30
            assert state['epoch']==epoch and state['global_step']==epoch*130 and report['checkpoint_sha256']==sha(path)
            assert {int(s['step']) for s in state['optimizer']['state'].values()}=={state['global_step']}
            assert all(s['weight_decay']==.05 for s in state['optimizer']['param_groups'])
            assert state['scheduler']['T_max']==3900
            assert report['evaluation_split']=='development_only' and report['rows'][0]['dataset']=='TextZoom/dev' and report['rows'][0]['samples']==837
            expected=val[epoch-1]['metrics'];actual=report['rows'][0]
            assert abs(expected['accuracy']-actual['accuracy'])<1e-12 and abs(expected['cer']-actual['cer'])<1e-12
            changed=sum(int(torch.count_nonzero(state['state_dict'][name]-param.detach())) for name,param in initial.named_parameters());assert changed>0
            checkpoints[kind]={'epoch':epoch,'global_step':state['global_step'],'sha256':report['checkpoint_sha256'],'changed_parameter_elements':changed,'independent_dev_matches_training_log':True}
        audit.append({'code':code,'config_matched':True,'teacher_frozen':True,'loss_identity_max_abs_error':residual,'train_sample_visits':sum(e['samples'] for e in rel),'initial_prediction_file_sha256':sha(Path(cfg['initial_predictions'])),'checkpoints':checkpoints})
    (OUT/'pilot-audit.json').write_text(json.dumps({'status':'passed','source_hashes_match_locked_protocol':True,'test_evaluated':False,'runs':audit},indent=2)+'\n')
    fields=['code','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','last5_accuracy_percent']
    with (OUT/'pilot-comparison.csv').open('w') as stream:
        w=csv.DictWriter(stream,fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(summary['runs'])
    by_code={r['code']:r for r in summary['runs']};variants=[by_code[c] for c in ['E3-A','E3-B']]
    check_text='；'.join(r['code']+' 满足 '+str(sum(r['promotion_checks']))+'/4' for r in variants)
    delta_text='；'.join(f"{r['code']} 相对 {base}：Last 词准 {r['last_accuracy_percent']-by_code[base]['last_accuracy_percent']:+.3f} 个百分点、CER {r['last_cer_percent']-by_code[base]['last_cer_percent']:+.3f}" for r in variants for base in ['E2','E1'])
    candidates=[r for r in variants if r['exploratory_candidate']]
    preferred=min(candidates,key=lambda r:r['last_cer_percent'])['code'] if candidates else None
    decision=f'当前主指标为 CER，开发集信号支持优先复核 {preferred}，同时保留另一组指标。' if preferred else '两组都未达到全部预设探索条件，应先分析原因，不扩展模块。'
    initial_stats=summary['statistics']['train'];confidence=confidence_diagnostics()
    names={'E1':'LR 有监督微调','E2':'普通 HR→LR CTC 序列 KD','E3-A':'教师正确性门控 KD','E3-B':'教师置信度加权 KD'}
    lines=['# E3 单种子最小验证结果','','2026-11-05。固定 seed 42、相同官方 Tiny 初始化、同一训练/开发划分、30 Epoch / 3900 更新。只新增 E3-A 与 E3-B 两个模型，E1/E2 复用已有 seed42。**本轮新 E3 没有运行 TextZoom 测试集，也未启动 E4/E5/E6 或多种子扩展。**','','## 开发集结果（837 张 LR）','','| 方法 | Last 词准 % ↑ | Last CER % ↓ | Best 词准 % ↑ | Best CER % ↓ | 末5轮平均词准 % ↑ |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary['runs']:lines.append('| '+row['code']+' '+names[row['code']]+' | '+' | '.join(f'{row[k]:.3f}' for k in fields[1:])+' |')
    lines+=['','Best 仅由开发集词准确率选择；CER 是独立报告的指标，不能把 Best CER 当作全训练过程最低 CER。E3 开发集逐轮曲线已保存，E1/E2 历史日志没有逐轮 CER，保留其 Best/Last 独立重算结果，不补造曲线。','','## 预先锁定的探索条件','','比较 E2：Last CER 降低、Last 词准不降、末五轮平均词准不降、Best 词准不降。'+check_text+'。'+delta_text+'。','','这是单种子开发信号。四个条件不是统计显著性检验，不能证明种子稳定性，也不自动授权正式多种子扩展。'+decision+'不按测试成绩挑选方法。','','## 权重定义与训练审计','','E3-A：教师 HR 的贪心转写与训练真值在小写字母数字规范化后完全相等则权重 1，否则 0。E3-B：贪心转写的 CTC 序列概率（对所有有效路径求和）按转写长度归一化后取指数；空转写以长度 1 为分母。没有拟合阈值、调温度或增加超参数搜索。','','两组都使用 `sum(w * KD) / sum(w)`，全零批次令 KD=0，所有样本的监督 CTC 保留。按批归一化排除简单把所有 KD 权重整体缩小的效应，但加权会改变样本难度和损失分布；现有四组不足以完全排除“强度变化”解释，不能把 Loss 更小当作知识过滤机制已证明有效。','','两组源代码 SHA256 与开跑前锁定协议一致；学生初始化一致、教师状态不变；模型参数确实更新，Best/Last 独立开发集成绩与训练日志完全一致。所有 30 轮均统计全部 16522 个训练样本，优化器计数及调度器完整。详见 [审计](pilot-audit.json)。','','## 需要的门控诊断','',f"训练前参考：HR 教师正确 {initial_stats['teacher_correct']}/{initial_stats['samples']}（{100*initial_stats['teacher_correct']/initial_stats['samples']:.3f}%）；错误 {initial_stats['teacher_wrong']}/{initial_stats['samples']}（{100*initial_stats['teacher_wrong']/initial_stats['samples']:.3f}%）。被门控组中初始 LR 学生原本正确 {initial_stats['gated_initial_student_correct']} 张（{100*initial_stats['gated_initial_student_correct']/initial_stats['teacher_wrong']:.3f}%）。初始参考是同一官方 Tiny 的 BF16 eval，不是训练中不断变化的学生，也不是 E1 训练后的学生。",'','| 方法 | 教师正确 % | 硬门控掉 % | 门控中初始学生正确 % | 平均样本权重 | 有效样本比例 % | 未加权 KD 均值 | 实际加权 KD 均值 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summary['runs']:
        events=row['train_reliability']
        if not events:continue
        total=lambda key:sum(e[key] for e in events);n=total('samples');gated=total('gated');values=[100*total('teacher_correct')/n,100*gated/n,100*total('gated_initial_student_correct')/gated if gated else None,total('weight_sum')/n,100*total('weight_sum')**2/(n*total('weight_square_sum')),total('raw_kd_sum')/n,total('weighted_kd_sum')/n]
        lines.append('| '+row['code']+' | '+' | '.join(f'{v:.4f}' if v is not None else '无硬门控' for v in values)+' |')
    lines+=['','有效样本比例为 `(Σw)^2/(NΣw²)`；统计的是整个训练过程的样本访问，不把 30 次重复访问当作独立图像。KD 均值按实际 batch 样本数汇总，包含第一轮训练分布，但不再乘 λ warmup。','',f"教师正确样本平均置信分数 {confidence['teacher_correct']['mean']:.3f}，错误样本 {confidence['teacher_wrong']['mean']:.3f}；错误组仍有 {confidence['teacher_wrong']['score_at_least_0_9']}/{confidence['teacher_wrong']['samples']} 张分数 ≥0.9。该分数不是已校准的正确概率，软权重不能保证消除自信错误。分箱仅用于诊断，没有用于选择训练阈值。详见 [置信度诊断](confidence-diagnostics.json)。",'','## 纠错与新增错误（固定 Last，开发集）','','| 方法 | 对照 | HR 教师分组 | 图数 | 新增正确 | 丢失正确 | 净变化 |','| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for row in summary['runs']:
        if not row['code'].startswith('E3'):continue
        for contrast in ['E1','E2']:
            for group in ['all','teacher_correct','teacher_wrong']:
                g=row['vs_'+contrast][group];lines.append(f"| {row['code']} | {contrast} | {group} | {g['samples']} | {g['gains']} | {g['harms']} | {g['gains']-g['harms']:+d} |")
    lines+=['','开发集教师分组沿用冻结 HR 教师的 BF16 训练前参考，学生预测为 FP32 eval；它用于解释结果，门控本身只发生在训练样本，不对开发样本执行 KD 更新。组间计数是关联分析，不是因果归因。','','## 来源核查及下一阶段边界','','官方来源表与本地全量精确图像核查见 [TextZoom 来源核查](来源重叠核查.md)。场景级近重复尚未排除，独立外部测试没有在本轮建立，不能把开发集提升称为跨数据集泛化。','','本轮到此完成：保留两个候选及全部不利指标，不选择测试 checkpoint，不机械叠加质量或对齐模块。种子稳定性及独立泛化仍是进入正式研究时需要验证的条件。','','数据导出：[CSV](pilot-comparison.csv)、[完整诊断 JSON](pilot-summary.json)、[开跑前协议](locked-pilot.json)。SwanLab 原地址的“E3 开发验证”页显示本轮数据；原先三种子主基线与 Proof 保持独立。']
    (OUT/'E3最小验证结果.md').write_text('\n'.join(lines)+'\n');print('E3 audit and report complete')
if __name__=='__main__':main()
