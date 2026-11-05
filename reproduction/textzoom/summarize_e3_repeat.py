"""Three-seed development summaries, paired sample effects and checkpoint audits."""
import csv,json,math,statistics
from pathlib import Path
import torch
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.data import normalize
from reproduction.textzoom.train import digest
from reproduction.textzoom.e3_pilot import read,sha,save,cases
from reproduction.textzoom.e3_repeat import prediction_path,OUT,FAMILIES

METRICS=['accuracy_percent','cer_percent']
def aggregate(runs):
    result=[]
    for kind in ['last','best','last5']:
        for code in FAMILIES:
            rows=[r for r in runs if r['code']==code];assert sorted(r['seed'] for r in rows)==[42,43,44]
            item={'code':code,'checkpoint_kind':kind,'seeds':[42,43,44],'n_seeds':3}
            for metric in METRICS:
                values=[r[kind+'_'+metric] for r in rows if r[kind+'_'+metric] is not None]
                item[metric+'_mean']=statistics.mean(values) if len(values)==3 else None
                item[metric+'_std']=statistics.stdev(values) if len(values)==3 else None
            result.append(item)
    return result

def audit(runs):
    fixed=read(OUT/'locked-repeat-protocol.json');assert all(sha(ROOT/name)==value for name,value in fixed['source_sha256'].items())
    initial,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');initial_hash=digest(initial);results=[]
    for run in runs:
        folder=Path(run['folder']);cfg=read(folder/'config.json');done=read(folder/'completed.json');assert cfg['seed']==run['seed'] and done['global_step']==3900 and not done['smoke']
        assert cfg['student_initial_sha256']==initial_hash and cfg['epochs']==30 and cfg['batch_size']==128 and cfg['lr']==1e-4 and cfg['samples']==4 and cfg['kd_weight']==1
        if run['code']!='E1':assert done['teacher_unchanged'] and cfg['teacher_state_sha256']==initial_hash
        events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()];val=[e for e in events if e['event']=='validation'];assert len(val)==30
        expected_best=max(val,key=lambda e:e['metrics']['accuracy'])['epoch'];checkpoints={}
        for kind in ['last','best']:
            path=folder/(kind+'.pth');report=read(Path(run['reports'][kind]));state=torch.load(path,map_location='cpu',weights_only=False);epoch=30 if kind=='last' else expected_best
            assert state['epoch']==epoch and state['global_step']==epoch*130 and report['checkpoint_sha256']==sha(path)
            assert {int(v['step']) for v in state['optimizer']['state'].values()}=={epoch*130}
            assert all(p['weight_decay']==.05 for p in state['optimizer']['param_groups']) and state['scheduler']['T_max']==3900
            assert report['evaluation_split']=='development_only' and report['rows'][0]['samples']==837 and report['rows'][0]['dataset']=='TextZoom/dev'
            assert abs(report['rows'][0]['accuracy']-val[epoch-1]['metrics']['accuracy'])<1e-12
            if 'cer' in val[epoch-1]['metrics']:assert abs(report['rows'][0]['cer']-val[epoch-1]['metrics']['cer'])<1e-12
            assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
            changed=sum(int(torch.count_nonzero(state['state_dict'][name]-param.detach())) for name,param in initial.named_parameters());assert changed>0
            checkpoints[kind]={'epoch':epoch,'steps':epoch*130,'sha256':report['checkpoint_sha256'],'changed_parameter_elements':changed}
        if run['code'].startswith('E3'):
            assert cfg['weight_mode']==('correct' if run['code']=='E3-A' else 'confidence')
            reliability=[e for e in events if e['event']=='reliability'];assert len(reliability)==30 and all(e['samples']==16522 for e in reliability)
        results.append({'code':run['code'],'seed':run['seed'],'checks_passed':True,'checkpoints':checkpoints})
    save(OUT/'repeat-audit.json',{'status':'passed','runs':results,'source_hashes_match_pilot':True,'test_evaluated':False})

def analyze_samples(runs):
    lookup={(r['code'],r['seed']):r for r in runs};teacher=cases(ROOT/'reproduction/runs/textzoom-e3/diagnostics/dev-reliability.jsonl')
    predictions={(r['code'],r['seed']):cases(prediction_path(r['reports']['last'])) for r in runs}
    assert all(p.keys()==teacher.keys() and len(p)==837 for p in predictions.values())
    summary=[];details=[];paired=[]
    for candidate in ['E3-A','E3-B']:
        for baseline in ['E1','E2']:
            grouped=[]
            for seed in [42,43,44]:
                a,b=lookup[(candidate,seed)],lookup[(baseline,seed)]
                for kind in ['last','best','last5']:
                    ac,bc=a[kind+'_cer_percent'],b[kind+'_cer_percent']
                    paired.append({'candidate':candidate,'baseline':baseline,'seed':seed,'checkpoint_kind':kind,'accuracy_change_pp':a[kind+'_accuracy_percent']-b[kind+'_accuracy_percent'],'cer_change_pp':ac-bc if ac is not None and bc is not None else None})
                groups={key:{'samples':0,'gains':0,'harms':0,'character_edit_delta':0} for key in ['all','teacher_correct','teacher_wrong']}
                for key,t in teacher.items():
                    cand,base=predictions[(candidate,seed)][key],predictions[(baseline,seed)][key];assert cand['ground_truth']==base['ground_truth']==t['ground_truth']
                    gt=normalize(t['ground_truth']);delta=Levenshtein.distance(normalize(cand['prediction']),gt)-Levenshtein.distance(normalize(base['prediction']),gt)
                    for group in ['all','teacher_correct' if t['teacher_correct'] else 'teacher_wrong']:
                        g=groups[group];g['samples']+=1;g['gains']+=not base['correct'] and cand['correct'];g['harms']+=base['correct'] and not cand['correct'];g['character_edit_delta']+=delta
                assert abs(100*(groups['all']['gains']-groups['all']['harms'])/837-(a['last_accuracy_percent']-b['last_accuracy_percent']))<1e-9
                chars=read(Path(a['reports']['last']))['rows'][0]['characters']
                assert abs(100*groups['all']['character_edit_delta']/chars-(a['last_cer_percent']-b['last_cer_percent']))<1e-9
                grouped.append({'seed':seed,'groups':groups})
            stable_gain=stable_harm=mixed=any_change=char_gain=char_harm=char_mixed=0
            for key,t in teacher.items():
                row={'candidate':candidate,'baseline':baseline,'sample_id':key,'teacher_correct':t['teacher_correct']}
                effects=[];edit_effects=[]
                for seed in [42,43,44]:
                    cand,base=predictions[(candidate,seed)][key],predictions[(baseline,seed)][key]
                    effect=int(cand['correct'])-int(base['correct']);effects.append(effect);row[f'seed{seed}_word_effect']=effect
                    gt=normalize(t['ground_truth']);row[f'seed{seed}_character_edit_delta']=Levenshtein.distance(normalize(cand['prediction']),gt)-Levenshtein.distance(normalize(base['prediction']),gt)
                edit_effects=[row[f'seed{seed}_character_edit_delta'] for seed in [42,43,44]]
                char_gain+=all(e<0 for e in edit_effects);char_harm+=all(e>0 for e in edit_effects);char_mixed+=any(e<0 for e in edit_effects) and any(e>0 for e in edit_effects)
                stable_gain+=all(e==1 for e in effects);stable_harm+=all(e==-1 for e in effects);mixed+=1 in effects and -1 in effects;any_change+=any(e!=0 for e in effects);details.append(row)
            primary=[p for p in paired if p['candidate']==candidate and p['baseline']==baseline and p['checkpoint_kind']=='last']
            summary.append({'candidate':candidate,'baseline':baseline,'unique_dev_images':837,'seed_count':3,'accuracy_improved_seeds':sum(p['accuracy_change_pp']>0 for p in primary),'accuracy_tied_seeds':sum(p['accuracy_change_pp']==0 for p in primary),'cer_improved_seeds':sum(p['cer_change_pp']<0 for p in primary),'accuracy_change_pp_mean':statistics.mean(p['accuracy_change_pp'] for p in primary),'accuracy_change_pp_std':statistics.stdev(p['accuracy_change_pp'] for p in primary),'cer_change_pp_mean':statistics.mean(p['cer_change_pp'] for p in primary),'cer_change_pp_std':statistics.stdev(p['cer_change_pp'] for p in primary),'gain_in_all_three_seeds':stable_gain,'harm_in_all_three_seeds':stable_harm,'gain_and_harm_across_seeds':mixed,'changed_in_any_seed':any_change,'character_edits_reduced_in_all_three':char_gain,'character_edits_increased_in_all_three':char_harm,'character_edit_gain_and_harm_across_seeds':char_mixed,'per_seed':grouped})
    with (OUT/'sample-consistency.csv').open('w') as stream:
        w=csv.DictWriter(stream,list(details[0]),lineterminator='\n');w.writeheader();w.writerows(details)
    return paired,summary

def main():
    data=read(OUT/'repeat-summary.json');assert data['status']=='complete' and data['test_evaluated'] is False and len(data['runs'])==12
    runs=data['runs'];audit(runs);stats=aggregate(runs);paired,samples=analyze_samples(runs)
    result={'status':'complete','stage':'three_seed_development_only','unique_images':837,'seeds':[42,43,44],'test_evaluated':False,'aggregate':stats,'paired_seed_differences':paired,'sample_comparisons':samples,'limitations':['Three seeds reuse the same 837 development images; do not claim 2511 independent images.','Development results are not held-out test or external generalization evidence.','n=3 does not by itself establish statistical significance; no hypothesis test is reported.','Historical E1/E2 did not log per-epoch CER, so their final-five CER is unavailable.','Weighting rules are frozen, but loss-strength and sample-difficulty explanations are not fully separated.']}
    save(OUT/'three-seed-analysis.json',result)
    with (OUT/'three-seed-comparison.csv').open('w') as stream:
        w=csv.DictWriter(stream,list(stats[0]),lineterminator='\n');w.writeheader();w.writerows(stats)
    with (OUT/'paired-seed-differences.csv').open('w') as stream:
        w=csv.DictWriter(stream,list(paired[0]),lineterminator='\n');w.writeheader();w.writerows(paired)
    lines=['# E3-A / E3-B 三种子开发集复核','','规则、训练实现和超参数冻结；只补 seed43/44 的 A、B 共四个训练，复用 seed42 与所有 E1/E2。每次均为相同官方 Tiny 初始化、16522 训练图、837 开发图、30 Epoch / 3900 更新。所有结果均为开发集，未新增测试推理，未启动 E3-C / E4 / E5 / 独立泛化。','','## 三种子汇总','','数值为百分数均值 ± 种子样本标准差，不是置信区间。主比较为固定预算 Last；Best 只由开发集词准确率选择，末五轮平均单独保留。','','| 检查点 | 方法 | 词准确率 % ↑ | CER % ↓ |','| --- | --- | ---: | ---: |']
    for r in stats:
        fmt=lambda metric:f"{r[metric+'_mean']:.3f} ± {r[metric+'_std']:.3f}" if r[metric+'_mean'] is not None else '历史日志未记录'
        lines.append(f"| {r['checkpoint_kind']} | {r['code']} | {fmt('accuracy_percent')} | {fmt('cer_percent')} |")
    lines+=['','## 固定 Last：逐种子变化','','| 方法 | 对照 | Seed | 词准变化 pp ↑ | CER 变化 pp ↓ |','| --- | --- | ---: | ---: | ---: |']
    for r in paired:
        if r['checkpoint_kind']=='last':lines.append(f"| {r['candidate']} | {r['baseline']} | {r['seed']} | {r['accuracy_change_pp']:+.3f} | {r['cer_change_pp']:+.3f} |")
    lines+=['','## 当前结论（固定 Last）','']
    for candidate in ['E3-A','E3-B']:
        a=next(r for r in samples if r['candidate']==candidate and r['baseline']=='E1');b=next(r for r in samples if r['candidate']==candidate and r['baseline']=='E2')
        lines.append(f"- {candidate}：相对 E1，词准 {a['accuracy_improved_seeds']}/3 种子提高、CER {a['cer_improved_seeds']}/3 改善；相对 E2，词准 {b['accuracy_improved_seeds']}/3 提高、CER {b['cer_improved_seeds']}/3 改善。平均相对 E2 的词准变化 {b['accuracy_change_pp_mean']:+.3f} pp，CER 变化 {b['cer_change_pp_mean']:+.3f} pp。")
    lines+=['','不能将一种指标的一致改善扩大为所有指标稳定获益；尤其要保留任何词准下降的种子。本轮不启动联合 E3-C 或新算法，下一阶段仍需独立测试与必要的机制验证。']
    indexed={(r['code'],r['checkpoint_kind']):r for r in stats}
    best_a=indexed[('E3-A','best')]['cer_percent_mean'];best_e2=indexed[('E2','best')]['cer_percent_mean']
    lines.append(f'Best 按词准选模时，A 的平均 CER 相对 E2 变化 {best_a-best_e2:+.3f} pp；不能把固定 Last 的 CER 改善说成所有选模口径都成立。两个 E3 的 Best 平均词准均未超过 E1；完整口径见上表。')
    lines+=['','## 纠错是否在种子间一致','','| 方法 | 对照 | 词准提高种子数 | CER 改善种子数 | 三种子都纠正的图数 | 三种子都引入错误的图数 | 不同种子既获益又受损的图数 |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in samples:lines.append(f"| {r['candidate']} | {r['baseline']} | {r['accuracy_improved_seeds']}/3 | {r['cer_improved_seeds']}/3 | {r['gain_in_all_three_seeds']} | {r['harm_in_all_three_seeds']} | {r['gain_and_harm_across_seeds']} |")
    lines+=['','## 每张图的字符编辑数一致性','','| 方法 | 对照 | 三种子都减少字符错误 | 三种子都增加字符错误 | 不同种子既减少又增加 |','| --- | --- | ---: | ---: | ---: |']
    for r in samples:lines.append(f"| {r['candidate']} | {r['baseline']} | {r['character_edits_reduced_in_all_three']} | {r['character_edits_increased_in_all_three']} | {r['character_edit_gain_and_harm_across_seeds']} |")
    lines+=['','## 逐种子得失及教师分组','','| 方法 | 对照 | Seed | HR 教师分组 | 图数 | 新增正确 | 丢失正确 | 字符编辑数变化 ↓ |','| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for c in samples:
        for r in c['per_seed']:
            for group,g in r['groups'].items():lines.append(f"| {c['candidate']} | {c['baseline']} | {r['seed']} | {group} | {g['samples']} | {g['gains']} | {g['harms']} | {g['character_edit_delta']:+d} |")
    lines+=['','## 权重与解释边界','','A 的权重为规范化后教师 HR 转写与训练标签一致时 1，否则 0。B 的权重为 `P_CTC(贪心转写|HR)^(1/max(转写长度,1))`，其中 CTC 概率对所有有效路径求和；温度 1，无阈值筛选、校准或新搜索。按批内权重和归一化 KD，外层 λ=1、首轮 warmup，监督 CTC 保留所有样本。','','B 的权重计算不使用真实标签；其正确性监控可以读标签，但不参与该权重。当前整个训练仍使用带标签 CTC，不能称为无标签蒸馏。A 使用已有训练标签作可靠性门控，并未新增标注需求。','','三个种子不改变初始模型参数，只改变数据顺序、dropout 和 CTC 采样的随机流。所有六个 E3 的 Best/Last 与对照权重、配置、源代码、优化器步数和验证选模均有审计；细节见 [repeat-audit.json](repeat-audit.json)。','','同一批 837 张开发图在三个种子下重复评估，不能按 2511 个独立样本统计。这里报告一致性而不宣称显著性；独立测试和场景级近重复核查仍待完成。过滤与置信度权重可能改变损失强度及样本难度，仍不能完全作因果解释。','','导出：[三种子汇总 CSV](three-seed-comparison.csv)、[配对差值 CSV](paired-seed-differences.csv)、[逐图跨种子一致性](sample-consistency.csv)、[完整分析 JSON](three-seed-analysis.json)。原单种子探索及来源核查保留在相邻 e3 目录，旧 Proof 不修改。']
    (OUT/'三种子开发验证结果.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'complete','last':[r for r in stats if r['checkpoint_kind']=='last'],'consistency':[{k:v for k,v in c.items() if k!='per_seed'} for c in samples]},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
