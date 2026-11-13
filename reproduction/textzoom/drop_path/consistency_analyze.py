"""Fixed-Last paired comparison to historical Dual LR, including deletions."""
import csv,json,statistics
import numpy as np
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import intervals
from reproduction.analysis.error_attribution import delta_rows
from reproduction.textzoom.base_curriculum.run import events
from reproduction.textzoom.drop_path.run import OUT,RUN,guard
from reproduction.textzoom.drop_path.analyze import cases,folder


def main():
    guard();cal=read(OUT/'consistency-calibration.json');rows=[];pairs=[];edits=[];words=[]
    for seed in [42,43,44]:
        candidate=RUN/f'Consistency-DualLR-seed{seed}';control=folder('dual','default',seed)
        cfg=read(candidate/'config.json');ref=read(control/'config.json');ev=events(candidate/'events.jsonl');old=events(control/'events.jsonl')
        assert cfg['consistency_weight']==cal['weight'] and cfg['calibration_sha256']==sha(OUT/'consistency-calibration.json')
        for k in ['student_initial_sha256','official_loss','official_optimizer','official_scheduler','effective_peak_lr','batch_size','epochs','train_samples','dev_samples']:
            assert cfg[k]==ref[k],(seed,k)
        for k in ['samples','sample_order_sha256','augmented_input_sha256','infeasible_ids']:
            assert [r[k] for r in ev if r['event']=='transfer_epoch']==[r[k] for r in old if r['event']=='transfer_epoch'],(seed,k)
        assert [r['lr'] for r in ev if r['event']=='train']==[r['lr'] for r in old if r['event']=='train']
        assert len([r for r in ev if r['event']=='consistency_gradient_check'])==3
        a,b=cases(candidate),cases(control);keys=sorted(a);lengths=np.array([a[k]['gt_length'] for k in keys])
        for code,values in [('Consistency-DualLR',a),('Domain-L',b)]:
            rows.append(dict(code=code,seed=seed,accuracy=100*sum(r['correct'] for r in values.values())/837,cer=100*sum(r['edits'] for r in values.values())/4303,
                **{k:sum(r[k] for r in values.values()) for k in ['deletions','substitutions','insertions']}))
        pairs.append(dict(seed=seed,**delta_rows(a,b)));edits.append([b[k]['edits']-a[k]['edits'] for k in keys]);words.append([int(a[k]['correct'])-int(b[k]['correct']) for k in keys])
    stats=intervals(np.array(edits),np.array(words),lengths)
    passed=stats['cer_improvement_pp']>=.15 and stats['cer_improved_seeds']>=2 and stats['word_improvement_pp']>=0
    result=dict(status='complete',decision='达到预设探索门槛' if passed else '未达到预设门槛，停止',passed=passed,dataset='TextZoom/reused-Dev837',checkpoint='Last30',
        rows=rows,per_seed=pairs,statistics=stats,calibration=cal,scope='3 paired seeds; no ESTR/test; same 837 images; no claim of independent generalization or novelty')
    save(OUT/'consistency-comparison.json',result)
    for name,values in [('consistency-metrics.csv',rows),('consistency-paired.csv',pairs)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n');writer.writeheader();writer.writerows(values)
    lines=['# 同图双前向对称KL：三种子比较','',
        '按2×2预设条件通过后才执行；固定同图双LR、原CTC+SGM、同一模型与预算。仅新增同图逐帧双向KL，不使用HR教师。',
        f"训练集一个批次、E1 seed42 Last模型校准λ={cal['weight']:.8f}，使初始KL项为原始监督中加权CTC项的10%；固定用于全部种子，未用Dev调权重。",'',
        '| 方法 | 词准% ± SD | CER% ± SD | 删除 ± SD |','|---|---:|---:|---:|']
    for code in ['Domain-L','Consistency-DualLR']:
        subset=[r for r in rows if r['code']==code]
        lines.append(f"| {code} | {statistics.mean(r['accuracy'] for r in subset):.3f} ± {statistics.stdev(r['accuracy'] for r in subset):.3f} | {statistics.mean(r['cer'] for r in subset):.3f} ± {statistics.stdev(r['cer'] for r in subset):.3f} | {statistics.mean(r['deletions'] for r in subset):.2f} ± {statistics.stdev(r['deletions'] for r in subset):.2f} |")
    lines+=['',f"预设判定：**{result['decision']}**。CER改善{stats['cer_improvement_pp']:+.3f}pp，词准变化{stats['word_improvement_pp']:+.3f}pp，CER改善{stats['cer_improved_seeds']}/3；CER交叉区间{stats['crossed_seed_image_ci95']['cer']}。",'',
        '| seed | 词准变化pp | CER改善pp | 删除变化 | 替换变化 | 插入变化 |','|---|---:|---:|---:|---:|---:|']
    for r in pairs:lines.append(f"| {r['seed']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['deletions_increase']:+d} | {r['substitutions_increase']:+d} | {r['insertions_increase']:+d} |")
    lines+=['','两次输入完全相同且时间轴长度相同，逐帧KL无需跨图像几何对齐；随机预测仍可能产生不同的CTC尖峰。blank参与KL，没有证明其不会主导损失。',
        '五种子机制矩阵与本三种子实验都使用已反复选择的Dev837；不能声称独立泛化。实验不测试ESTR或TextZoom Test，不声称R-Drop思想原创。']
    (OUT/'consistency-report.md').write_text('\n'.join(lines)+'\n');guard();print(json.dumps(dict(passed=passed,statistics=stats),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
