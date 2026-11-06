"""CPU-only review of completed trials; additional cap contrasts are post hoc."""
import json
import statistics
from pathlib import Path
from reproduction.textzoom.analyze_attribution import cases,error_comparison,OUT,ROOT
from reproduction.textzoom.paired_comparison import read,save,paired_arrays,intervals


def main():
    summary=read(OUT/'summary.json');analysis=read(OUT/'analysis.json');assert summary['status']==analysis['status']=='complete' and len(summary['runs'])==15
    seeds=[42,43,44];lookup={(r['code'],r['seed']):r for r in summary['runs']};comparisons=[];groups=[]
    for baseline in ['APCRD-E1','APCRD-E3B']:
        candidate='APCRD-Cap';stats=intervals(*paired_arrays([lookup[candidate,s]['reports']['last'] for s in seeds],[lookup[baseline,s]['reports']['last'] for s in seeds]))
        comparisons.append({'candidate':candidate,'baseline':baseline,'posthoc':True,**stats})
        details=[]
        for seed in seeds:
            detail,_=error_comparison(cases(lookup[candidate,seed]['reports']['last']),cases(lookup[baseline,seed]['reports']['last']),seed);details.append(detail)
        groups.append({'candidate':candidate,'baseline':baseline,'posthoc':True,'per_seed':details})
    reproduction=analysis['historical_baseline_reproduction'];warmup=[r for r in analysis['consistency'] if 'warmup_epoch5_weights_exact' in r]
    checks={'full_runs_completed':15,'optimizer_steps_per_tensor':3900,'trainable_tensors':174,'examples_per_run':495660,'same_order_and_cuda_rng':all(r['same_all_30_epoch_data_order'] and r['same_all_30_epoch_cuda_rng'] for r in analysis['consistency']),'historical_baselines_exact':sum(r['final_weights_exact'] and r['optimizer_state_exact'] for r in reproduction),'historical_baselines_total':6,'warmup_exact':sum(r['warmup_epoch5_weights_exact'] for r in warmup),'warmup_total':9,'teacher_frozen_and_finite_checked':True,'new_test_inference':False}
    cleanup=read(ROOT/'reproduction/results/paper-evidence/debug-cleanup-manifest.json');assert cleanup['status']=='complete' and cleanup['formal_completions_unchanged']
    budgets=[]
    for code in ['APCRD-E1','APCRD-E3B','APCRD-Schedule','APCRD-Cap','APCRD-Full']:
        totals=[]
        for r in summary['runs']:
            if r['code']!=code:continue
            folder=ROOT/str(r['folder']).removeprefix('/workspace/')
            epochs=[x for x in map(json.loads,(folder/'events.jsonl').read_text().splitlines()) if x['event']=='transfer_epoch']
            totals.append(sum(x['kd_schedule_sum']*130 for x in epochs))
        assert max(totals)-min(totals)<1e-8
        budgets.append({'code':code,'scheduled_coefficient_sum_per_run':statistics.mean(totals),'same_for_all_3_seeds':True})
    budget_audit={'status':'complete','budget':budgets,'scheduled_vs_e3b_ratio':budgets[2]['scheduled_coefficient_sum_per_run']/budgets[1]['scheduled_coefficient_sum_per_run'],'interpretation':'Same3900 optimizer steps does not imply same integrated KD coefficient. Schedule changes timing and coefficient mass; sums are not AdamW update or gradient budgets.'}
    save(OUT/'coefficient-budget-audit.json',budget_audit)
    result={'status':'complete','headline':'简化版“调度＋范数限制”相对E1的词准三种子均提高；完整APCRD没有全面超过E3-B。CER优势尚未建立。','audit':checks,'coefficient_budget_audit':budget_audit,'posthoc_cap_comparisons':comparisons,'posthoc_cap_error_analysis':groups,'interpretation':['Same architecture and six exact baseline reproductions support attributing within-protocol differences to training policies and stochastic trajectories, not an architecture change.','This does not establish that architectural capacity or lost LR information is irrelevant.','Projection is not supported by this trial: full APCRD has worse mean CER than schedule-only in3/3 paired seeds. Intervals still overlap zero.','Cap has3/3 word-accuracy gains over E1, but this was selected after reading the five-method table; it remains exploratory, not independent confirmation.','All development data have been reused; no final test/generalization claim is made.'],'cleanup':{'removed_files':cleanup['removed_files'],'removed_bytes':cleanup['removed_bytes'],'text_archive_bytes':cleanup['archive_bytes'],'formal_runs_preserved':True}}
    save(OUT/'review.json',result)
    lines=['# APCRD实验审核与清理结论','','15次正式训练全部完成；最后CPU证据打包因漏导入SHA函数报错，已修复并重新生成清单，没有重训或改动模型权重。','','## 训练是否可信','','- E1/E3-B三个种子共6次，最终参数和AdamW状态全部逐比特复现历史结果。','- 三个渐进分支×三个种子，5轮预热权重全部逐比特匹配本轮E1。','- 初始化、全部30轮样本顺序和学生CUDA随机数状态逐种子核对一致。','- 每次174个参数张量各3900次更新，495660次样本曝光；教师冻结、权重有限、Best/Last开发重评估检查通过。','- 旧APCRD-v1与新统一入口结果分开保存，不混合补种子。','','## 到底有没有进步','','|方法|三种子词准均值±SD %|CER均值±SD %|','|---|---:|---:|']
    for r in analysis['aggregate']:lines.append(f"|{r['label']}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','完整APCRD相对E1的词准平均+0.398pp、CER仅改善0.039pp；相对E3-B的CER更差0.349pp，不能说全面成功。','仅调度对比完整APCRD，完整版本CER在3/3种子都更差；对比有范数限制的版本，增加冲突投影后平均词准和CER均变差。当前结果不支持保留投影，但小样本区间仍跨零，不能扩展为所有梯度投影都无效。','','最值得保留的简化候选是“调度＋范数限制”：相对E1的词准在3/3种子提高，平均+0.757pp；CER只改善0.139pp，且仍落后E3-B。这是看完主表后的探索性候选选择，额外配对区间单独标记posthoc，不冒充预设验证。','']
    for comp,detail in zip(comparisons,groups):
        s=detail['per_seed'];gain=statistics.mean(x['word_groups'].get('new_correct',{}).get('images',0) for x in s);lost=statistics.mean(x['word_groups'].get('lost_correct',{}).get('images',0) for x in s);wrong=statistics.mean(x['word_groups'].get('both_wrong',{}).get('edits_saved',0) for x in s)
        lines.append(f"相对{comp['baseline']}，简化版每个种子平均新增正确{gain:.2f}张、丢失正确{lost:.2f}张；双方仍错误组平均节省编辑数{wrong:+.2f}。CER配对跨种子/图像95%区间{comp['crossed_seed_image_ci95']['cer']}，词准区间{comp['crossed_seed_image_ci95']['word']}。")
    lines+=['','## 是否是结构原因','','本轮网络结构相同，因此观察到的差异来自训练策略及其随机训练轨迹，而非换了架构。但不能由此证明结构容量、分辨率信息损失不构成瓶颈，也不能保证继续调参一定提升。','建议保留E1、E3-B、简化候选为主对照，把投影降为负结果消融；当前不启动新Loss或更大模型。后续若继续，应优先验证简化候选的词级收益及仍错误样本中的字符损失，使用冻结规则和独立来源数据，避免继续反复挑开发集。','','## 清理与论文证据','','删除317个短跑/预检/调试产物，合计9,409,105,824字节（约8.76GiB）。被清理任务的配置、日志与事件已压缩为约3.5MiB证据包；删除清单记录每个文件原哈希。','全部正式实验、配置、日志、Best/Last及阶段权重、逐图预测、结果表、原始数据集与官方预训练权重保留；两个必要的三步基线参考Last权重保留。负结果是消融与研究过程证据，没有因为指标差而删除。','论文材料统一入口：`../../paper-evidence/README.md`。当前看板仍使用同一页面，旧实验在归档。','','本轮没有新测试集推理；三种子及复用开发集的证据不等于独立泛化。']
    lines+=['','补充预算核对：原E3-B全程蒸馏系数之和为3835.5，渐进方案为2275，仅为原来的59.31%。因此仅调度同时改变介入时机与累计KD强度，不能把差异全部解释成阶段时机；3900步相同不等于KD预算相同。这提供一个可检验的后续问题，但本轮没有继续调参或训练。']
    (OUT/'审核结论.md').write_text('\n'.join(lines)+'\n')
    print(result['headline'])

if __name__=='__main__':main()
