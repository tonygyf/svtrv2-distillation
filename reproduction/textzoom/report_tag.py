"""Same-seed TAG report; Last decision only, no inference or extra training."""
import csv,json
import torch
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import save,read,sha,cases

OUT=ROOT/'reproduction/results/textzoom/tag'
RUN=ROOT/'reproduction/runs/textzoom-tag/TAG-v1-seed42'


def main():
    data=read(OUT/'summary.json');rows=data['comparison']
    candidate=next(r for r in rows if r['code']=='TAG-v1');base=next(r for r in rows if r['code']=='E3-B')
    wa=candidate['last_accuracy_percent']-base['last_accuracy_percent'];cer=candidate['last_cer_percent']-base['last_cer_percent']
    labels={'stop':'未达到预设门槛；停止本候选，不自动追加变体或种子。','repeat_candidate':'达到单种子筛选门槛；仍须同种子配对复核，不宣称已超过 E3-B。','borderline':'处于边界区；最多保留一个后续变体，尚未自动启动。','boundary_inconclusive':'落在原规则未覆盖的边界；结论保留，不自动追加训练。'}
    data['finding']=f'TAG 相对同 seed42 E3-B：Last 词准 {wa:+.3f} pp，CER {cer:+.3f} pp。'+labels[data['decision']]
    current=cases(OUT/'TAG-v1-seed42-last-dev-predictions.jsonl');pairs=[]
    for code in ['E1','E2','E3-B']:
        base_cases=cases(ROOT/f'reproduction/results/textzoom/e3/{code}-last-dev-predictions.jsonl');assert set(base_cases)==set(current) and len(current)==837
        gains=harms=edits=0
        for key,row in current.items():
            gt=normalize(row['ground_truth']);before=base_cases[key];assert gt==normalize(before['ground_truth'])
            a,b=normalize(before['prediction']),normalize(row['prediction'])
            gains+=a!=gt and b==gt;harms+=a==gt and b!=gt;edits+=Levenshtein.distance(a,gt)-Levenshtein.distance(b,gt)
        pairs.append({'baseline':code,'seed':42,'word_gains':gains,'word_harms':harms,'net_word_corrections':gains-harms,'net_character_corrections':edits})
    state=torch.load(RUN/'last.pth',map_location='cpu',weights_only=False)
    optimizer=state['optimizer'];ids=[p for group in optimizer['param_groups'] for p in group['params']]
    assert set(ids)==set(optimizer['state']) and all(int(v['step'])==3900 for v in optimizer['state'].values())
    data['paired_samples']=pairs;data['training_audit']={'optimizer_parameter_tensors':len(ids),'all_optimizer_steps':3900,'teacher_unchanged':True,'test_inference':False,'last_sha256':sha(RUN/'last.pth')}
    save(OUT/'summary.json',data)
    columns=['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','best_epoch','last5_accuracy_percent','last5_cer_percent']
    with (OUT/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n');writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in rows)
    lines=['# TAG-KD v1 首轮开发验证','',data['finding'],'','仅 seed42 / 837 张复用开发图，主比较使用固定30轮 Last。Best 按开发集词准确率选择，不按测试集或 CER 挑选。','','|方法|Last词准 % ↑|Last CER % ↓|Best词准 %|Best CER %|Best轮|末5轮 CER %|','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        tail=f"{r['last5_cer_percent']:.3f}" if r['last5_cer_percent'] is not None else '—（历史未记录）'
        lines.append(f"|{r['code']}|{r['last_accuracy_percent']:.3f}|{r['last_cer_percent']:.3f}|{r['best_accuracy_percent']:.3f}|{r['best_cer_percent']:.3f}|{r['best_epoch']}|{tail}|")
    lines+=['','## 真实损失与门控','', '- E2/E3-B 原损失是 K=4、温度1的 Monte Carlo CTC 转写交叉熵：采样教师路径、CTC折叠后，计算学生对这些转写的长度归一化 NLL；不是逐帧 KL。','- 仅加入 g=max(0,1-pS/pT)，pT/pS 是真实标签 CTC 序列概率的长度归一化评分；用对数域稳定计算，g 不参与反传。','- 分子为 sum(c*g*loss)，分母仍为 sum(c)。不把 c*g 重新归一化，因此真实降低 KD 强度。','- 教师和学生都预测错误时 g 仍可能大；该门比较真实标签的相对解释能力，并非教师错误检测器。','- 真实标签 CTC 对全部训练样本保留；原Tiny初始化、教师冻结、bf16、AdamW/余弦调度、第一轮预热、batch128/lr1e-4/3900步均不变。','','## 审计与门控轨迹','', '- gate恒1时三步训练全部参数与原 E3-B 完全一致，并核对优化器状态。','- 单元测试覆盖 g无梯度、学生概率不低于教师时g=0、极小概率稳定计算及原分母不变。',f"- 全部 {len(ids)} 个优化器张量完成3900步，教师参数未变，Best/Last逐图推理与训练日志一致。",'','|Epoch|g均值|g>0.5 %|g与c相关系数|有效KD倍率 sum(cg)/sum(c)|','|---|---:|---:|---:|---:|']
    for r in data['run']['gate_epochs']:
        corr=f"{r['gate_confidence_correlation']:.4f}" if r['gate_confidence_correlation'] is not None else '未定义（零方差）'
        lines.append(f"|{r['epoch']}|{r['gate_mean']:.4f}|{100*r['gate_over_half_fraction']:.2f}|{corr}|{r['effective_kd_multiplier']:.4f}|")
    lines+=['','## 配对逐图得失（Last，事后描述）','','|对照|新增正确|丢失正确|净词纠错|净字符纠错|','|---|---:|---:|---:|---:|']
    for r in pairs:lines.append(f"|{r['baseline']}|{r['word_gains']}|{r['word_harms']}|{r['net_word_corrections']}|{r['net_character_corrections']}|")
    lines+=['','## 结论边界','', '- 不把单种子筛选结果当作三种子稳定收益或因果证据。开发集已反复使用，最终需要独立测试确认。','- 既有基线种子为42/43/44；123/2024没有同种子 E3-B，不能直接称为配对比较。只有通过首轮后才解决后续种子设计。','- 未增加字符项、Base教师、训练预算或测试集推理；本轮没有多种子、消融或变体。','- 预训练重叠已做本地像素审计：无原始/解码图像精确重合；标准尺寸哈希的一组重合是纯白图。场景级同源风险仍未完全排除，详见既有 e3/来源重叠核查.md。','- 原CTC蒸馏形式已是序列级；后续伪标签CTC将是教师目标分布的改变，并非从逐帧到序列的修复。']
    (OUT/'TAG首轮开发验证结果.md').write_text('\n'.join(lines)+'\n')
    print(data['finding'],flush=True)

if __name__=='__main__':main()
