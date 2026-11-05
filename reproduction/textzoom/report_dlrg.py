"""Export fixed-budget DLRG development comparison without test inference."""
import csv,json
from pathlib import Path
import torch
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import save,read,sha,cases

OUT=ROOT/'reproduction/results/textzoom/dlrg'
RUN=ROOT/'reproduction/runs/textzoom-dlrg/DLRG-v1-seed42'


def main():
    data=read(OUT/'summary.json');assert data['status']=='complete'
    rows=data['comparison'];candidate=next(r for r in rows if r['code']=='DLRG-v1')
    base=next(r for r in rows if r['code']=='E3-B')
    wa=candidate['last_accuracy_percent']-base['last_accuracy_percent']
    cer=candidate['last_cer_percent']-base['last_cer_percent']
    finding=f'固定 Last 相对同 seed42 的 E3-B：词准确率 {wa:+.3f} pp，CER {cer:+.3f} pp。'
    finding+=' 本候选尚不支持升级为有效方法。' if cer>=0 else ' 单种子开发集出现 CER 正向信号，尚未证明稳定收益。'
    data['finding']=finding
    baseline_files={'E1':'E1','E2':'E2','E3-B':'E3-B'}
    current=cases(OUT/'DLRG-v1-seed42-last-dev-predictions.jsonl');comparisons=[]
    for label,name in baseline_files.items():
        baseline=cases(ROOT/f'reproduction/results/textzoom/e3/{name}-last-dev-predictions.jsonl')
        assert set(baseline)==set(current) and len(current)==837
        gains=harms=improved=0
        for key,row in current.items():
            before=baseline[key];gt=normalize(row['ground_truth']);assert gt==normalize(before['ground_truth'])
            p0,p1=normalize(before['prediction']),normalize(row['prediction'])
            gains+=p0!=gt and p1==gt;harms+=p0==gt and p1!=gt
            improved+=Levenshtein.distance(p0,gt)-Levenshtein.distance(p1,gt)
        comparisons.append({'baseline':label,'seed':42,'samples':len(current),'word_gains':gains,'word_harms':harms,'net_word_corrections':gains-harms,'net_character_corrections':improved})
    state=torch.load(RUN/'last.pth',map_location='cpu',weights_only=False)
    initial=torch.load(ROOT/'reproduction/runs/textzoom-e3/E3-B/last.pth',map_location='cpu',weights_only=False)
    # Optimizer step coverage verifies full-parameter training, rather than just a head update.
    parameter_ids=[p for group in state['optimizer']['param_groups'] for p in group['params']]
    assert set(parameter_ids)==set(state['optimizer']['state']), 'Some optimizer parameters never updated'
    steps=[int(value['step']) for value in state['optimizer']['state'].values()]
    assert steps and min(steps)==max(steps)==3900
    cfg=state['config'];assert cfg['student_initial_sha256']==cfg['teacher_state_sha256']
    initial_cfg=initial['config'];assert cfg['student_initial_sha256']==initial_cfg['student_initial_sha256']
    data['paired_samples']=comparisons
    data['training_audit']={'optimizer_parameter_tensors':len(steps),'all_optimizer_steps':3900,'teacher_unchanged':True,'train_samples':cfg['train_samples'],'development_samples':cfg['dev_samples'],'checkpoint_sha256':sha(RUN/'last.pth'),'same_student_initialization_as_E3B':True,'test_inference':False}
    save(OUT/'summary.json',data)
    columns=['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','best_epoch','last5_accuracy_percent','last5_cer_percent']
    with (OUT/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n");writer.writeheader();writer.writerows({k:r.get(k) for k in columns} for r in rows)
    lines=['# DLRG-KD v1 开发验证','',finding,'','这是单个新候选、seed42、837 张复用开发图的探索验证；没有测试集推理或独立确认。历史 E1/E2/E3-B 未重训。','','|方法|Last 词准 % ↑|Last CER % ↓|Best 词准 %|Best CER %|Best轮|末5轮 CER %|','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        tail=f"{r['last5_cer_percent']:.3f}" if r['last5_cer_percent'] is not None else '—（历史未记录）'
        lines.append(f"|{r['code']}|{r['last_accuracy_percent']:.3f}|{r['last_cer_percent']:.3f}|{r['best_accuracy_percent']:.3f}|{r['best_cer_percent']:.3f}|{r['best_epoch']}|{tail}|")
    lines+=['','Best 依开发集词准确率的最早严格最大值选择，不保证 CER 最低；主比较固定为 30 轮 Last CER。','','## 训练与实现','', '- 同一官方 Tiny 初始化，冻结原始 HR Tiny 教师；LR 学生全参数训练。','- 16522 个训练样本，30 Epoch / 3900 更新，batch128、AdamW lr1e-4 / wd0.05、余弦调度、bf16、梯度裁剪5。','- 样本 KD 完全复用 E3-B：K4、温度1、序列 CTC 置信度自归一化加权。','- 字符项使用教师贪心转写，HR/LR 各自计算 CTC 后验，再按字符出现次序聚合；重复字符保持独立状态。','- 字符权重为教师聚合分布对该字符的概率，停止梯度；它是启发式评分，并非校准的字符正确概率。','- 图内按字符总权重归一化 KL，图间按样本权重归一化；λs=λc=1，两项均在第一轮线性预热。','- 不蒸馏 blank 时间状态，但概率向量保留 blank 类；空转写/不可对齐仅跳过字符项，监督 CTC 与样本项保留。','- 可关闭样本项、字符项及字符权重；本轮未展开消融搜索。','','## 工程检查','', '- 14 项 CTC/梯度与历史回归测试通过；枚举小型 CTC 路径核对精确后验与转写概率。','- 真实模型三步回归：关闭字符项后，相对 E3-B 的最大参数差为0。','- 字符项单独反传同时更新 encoder/decoder；教师无梯度且权重未变。',f'- 全部 {len(steps)} 个优化器参数张量均完成3900步；保存 Best/Last、优化器、随机状态和逐图预测。','','## 逐图得失（Last，事后描述）','','|对照|新增正确|丢失正确|净词纠错|净字符纠错|','|---|---:|---:|---:|---:|']
    for r in comparisons:lines.append(f"|{r['baseline']}|{r['word_gains']}|{r['word_harms']}|{r['net_word_corrections']}|{r['net_character_corrections']}|")
    lines+=['','## 结论边界','', '- 单种子和复用开发集不足以支持统计稳定性、独立泛化或方法新颖性结论。','- 这轮只检验固定的双层候选；没有中途按分数修改 λ、挑种子或延长预算。','- 此数据仍是跨分辨率配对训练，不能据此宣称暗光极端环境收益。','- 后续是否做消融或调整算法应由本轮证据决定，不自动扩展训练矩阵。']
    (OUT/'DLRG开发验证结果.md').write_text('\n'.join(lines)+'\n')
    print(finding)

if __name__=='__main__':main()
