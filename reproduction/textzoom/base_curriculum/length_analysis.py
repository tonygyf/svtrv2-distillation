"""Post-hoc, output-only diagnosis; no new inference or change to the fixed tests."""
import csv
import json
from reproduction.textzoom.base_curriculum.run import OUT,RUN,reference,SEEDS,save
from reproduction.textzoom.data import normalize
from reproduction.textzoom.staged_repeat_analysis import cases_for


def main():
    report=json.loads((OUT/'comparison.json').read_text())
    contrasts={r['key']:r for r in report['comparisons']}
    rows=[]
    for course,name,control in [('reverse','KD-Reverse-Base','Order-Reverse'),
                                ('reverse','KD-Reverse-Tiny','Order-Reverse'),
                                ('forward','KD-S1-Base','StageAux-S1'),
                                ('hr-mr-hr','KD-HMH-Base','End-HMH')]:
        for seed in SEEDS:
            a=cases_for(RUN/f'{name}-seed{seed}','last');b=cases_for(reference(course,seed),'last')
            keys=sorted(a);assert a.keys()==b.keys()
            lengths_a=[len(normalize(a[k]['prediction'])) for k in keys]
            lengths_b=[len(normalize(b[k]['prediction'])) for k in keys]
            edit=next(r for r in contrasts[name+'/'+control]['per_seed'] if r['seed']==seed)['edit_type_reduction']
            delta=sum(lengths_a)-sum(lengths_b)
            assert delta==edit['delete']-edit['insert']
            rows.append(dict(candidate=name,control=control,seed=seed,predicted_characters_delta=delta,
                images_shorter=sum(x<y for x,y in zip(lengths_a,lengths_b)),
                images_longer=sum(x>y for x,y in zip(lengths_a,lengths_b)),
                deletion_error_increase=-edit['delete'],insertion_error_increase=-edit['insert'],
                substitution_error_reduction=edit['replace']))
    save(OUT/'output-length-diagnosis.json',dict(scope='Post-hoc descriptive diagnosis on fixed Last Dev837 predictions; not a new selection criterion.',rows=rows,
         validated='Prediction length differences are exact; edit-type counts use one RapidFuzz optimal path and can be ambiguous.',
         hypothesis='The existing KD objective averages teacher-sampled transcript NLL divided by each sampled transcript length. Audit its length weighting and blank behavior before adding mechanisms.',
         limits='No blank posterior or training-gradient causal intervention was measured; increased deletion is not proof of a blank mechanism.'))
    with (OUT/'output-length-diagnosis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    lines=['# 输出长度与缺字：事后诊断','','固定Last、仅使用已有Dev837预测，不追加推理或训练。','',
           '| 候选 / 对照 | 种子 | 预测字符总数变化 | 删除错误增加 | 替换错误减少 |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['candidate']} / {r['control']} | {r['seed']} | {r['predicted_characters_delta']:+d} | {r['deletion_error_increase']:+d} | {r['substitution_error_reduction']:+d} |")
    base_rows=[r for r in rows if r['candidate'].endswith('Base')]
    finding=f"Base KD的{sum(r['deletion_error_increase']>0 for r in base_rows)}/{len(base_rows)}次对照增加删除错误，{sum(r['predicted_characters_delta']<0 for r in base_rows)}/{len(base_rows)}次预测字符总数减少。部分替换错误同时减少，因此总CER可能近似不变。"
    lines+=['','预测长度差直接来自原始字符串，确定无歧义；插入/删除/替换分解依赖RapidFuzz选择的一条最优路径。',
            '',finding,
            '', '这是输出层面的现象，不是CTC blank因果证据。尚未采集blank后验或进行针对性的梯度干预。',
            '', '后续代码审查应优先核对现有K4 MC序列KD的目标：它对每条教师采样转写的NLL再除以该转写长度（空串分母为1），因此不是未经长度加权的序列交叉熵。此设计与缺字现象是否有关仍属合理假设，本轮不修改损失或补跑变体。']
    (OUT/'输出长度事后诊断.md').write_text('\n'.join(lines)+'\n')
    print(rows,flush=True)


if __name__=='__main__':main()
