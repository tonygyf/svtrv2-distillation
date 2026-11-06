"""Five-seed descriptive and paired uncertainty report, fixed Last decision."""
import csv,statistics
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save,read
from reproduction.textzoom.paired_comparison import paired_arrays,intervals

OUT=ROOT/'reproduction/results/textzoom/fd-five'

def main():
    data=read(OUT/'summary.json');assert data['status']=='complete' and len(data['runs'])==15
    seeds=[42,43,44,123,2024];codes=['E1','E3-B','E5-FD'];lookup={(r['code'],r['seed']):r for r in data['runs']}
    aggregate=[]
    for kind in ['last','best','last5']:
        for code in codes:
            rows=[lookup[code,seed] for seed in seeds];item={'code':code,'kind':kind,'n_seeds':5,'seeds':seeds}
            for metric in ['accuracy_percent','cer_percent']:
                values=[r[kind+'_'+metric] for r in rows]
                item[metric+'_mean']=statistics.mean(values) if all(v is not None for v in values) else None
                item[metric+'_std']=statistics.stdev(values) if all(v is not None for v in values) else None
            aggregate.append(item)
    contrasts=[]
    for candidate,baseline in [('E5-FD','E3-B'),('E5-FD','E1'),('E3-B','E1')]:
        a=[lookup[candidate,seed]['reports']['last'] for seed in seeds];b=[lookup[baseline,seed]['reports']['last'] for seed in seeds]
        arrays=paired_arrays(a,b);result=intervals(*arrays)
        contrasts.append({'candidate':candidate,'baseline':baseline,'seeds':seeds,**result})
    primary=contrasts[0];passed=primary['cer_improvement_pp']>=.3 and primary['cer_improved_seeds']>=4
    verdict='continue_to_ablation' if passed else 'stop_method_modifications'
    finding=f"E5-FD 相对 E3-B：五种子 Last CER 平均改善 {primary['cer_improvement_pp']:+.3f} pp，{primary['cer_improved_seeds']}/5 个种子改善。"+('达到预设开发筛选门槛；尚需消融与最终独立评估。' if passed else '未达到预设门槛，停止继续修改方法。')
    report={'status':'complete','seeds':seeds,'aggregate':aggregate,'contrasts':contrasts,'decision':verdict,'finding':finding,'test_evaluated':False,'limits':['All seeds reuse the same837 dev images.','Bootstrap estimates conditional/crossed uncertainty, not a universal resolution cutoff.','Five seeds and repeated dev reuse are insufficient for confirmatory causal or novelty claims.','Scene-level dependence is not modeled.']}
    save(OUT/'five-seed-analysis.json',report)
    with (OUT/'five-seed-comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,list(aggregate[0]),lineterminator='\n');writer.writeheader();writer.writerows(aggregate)
    with (OUT/'paired-seed-differences.csv').open('w') as f:
        writer=csv.DictWriter(f,['candidate','baseline','seed','cer_improvement_pp','word_improvement_pp'],lineterminator='\n');writer.writeheader()
        for r in contrasts:
            for i,seed in enumerate(seeds):writer.writerow({'candidate':r['candidate'],'baseline':r['baseline'],'seed':seed,'cer_improvement_pp':r['cer_per_seed_pp'][i],'word_improvement_pp':r['word_per_seed_pp'][i]})
    fmt=lambda x:'—' if x is None else f'{x:.3f}'
    lines=['# E5-FD 五种子配对开发验证','',finding,'','固定种子42/43/44/123/2024。复用六次已有训练，新增四次E1/E3-B及五次E5-FD；每次30轮3900步。全程仅主机GPU1串行。','','|方法|Last词准 %（均值±SD）|Last CER %（均值±SD）|','|---|---:|---:|']
    for r in aggregate:
        if r['kind']=='last':lines.append(f"|{r['code']}|{fmt(r['accuracy_percent_mean'])} ± {fmt(r['accuracy_percent_std'])}|{fmt(r['cer_percent_mean'])} ± {fmt(r['cer_percent_std'])}|")
    lines+=['','## 配对差值与不确定性','', '改善为正表示候选更好。区间均为95%，逐图及双向bootstrap为10000次百分位区间；区间没有多重比较校正，开发集已复用，不能当作预注册独立确认。','','|候选 / 对照|CER平均改善 pp|改善种子|条件于当前模型的逐图CI|同时重采样种子和图像CI|按种子配对t区间|','|---|---:|---:|---|---|---|']
    ci=lambda bounds:'['+', '.join(fmt(x) for x in bounds)+']' if bounds else '—'
    for r in contrasts:lines.append(f"|{r['candidate']} / {r['baseline']}|{r['cer_improvement_pp']:.3f}|{r['cer_improved_seeds']}/5|{ci(r['conditional_image_ci95']['cer'])}|{ci(r['crossed_seed_image_ci95']['cer'])}|{ci(r['paired_seed_t_ci95']['cer'])}|")
    lines+=['','## 每个种子的固定Last','','|Seed|E1 CER|E3-B CER|E5-FD CER|FD相对E3-B改善 pp|','|---|---:|---:|---:|---:|']
    for i,seed in enumerate(seeds):lines.append(f"|{seed}|{lookup['E1',seed]['last_cer_percent']:.3f}|{lookup['E3-B',seed]['last_cer_percent']:.3f}|{lookup['E5-FD',seed]['last_cer_percent']:.3f}|{primary['cer_per_seed_pp'][i]:+.3f}|")
    calibration=read(OUT/'calibration.json')
    lines+=['','## 实现与校准','', '- 教师/学生均为同一官方Tiny初始化；教师HR冻结，学生LR全参数更新。所有真实标签CTC保留，E3-B序列KD不变。','- 最后编码器特征为[B,256,4,32]；沿256通道做余弦距离，再平均4×32个位置。不引入投影层，当前不需要插值。',f"- 仅用训练集固定1024张图，按meanCTC/meanFD一次校准λ={calibration['lambda']:.8f}；全部种子共用，从第1步固定生效，未做网格搜索。",f"- 校准时CTC={calibration['mean_initial_ctc']:.6f}，FD={calibration['mean_initial_fd']:.6f}；8图梯度诊断中缩放FD/CTC编码器梯度范数比={calibration['gradient_ratio_fd_over_ctc']:.4f}。损失尺度相当不保证梯度尺度相当。",'- FD关闭时，真实模型三步参数及优化器状态与原E3-B完全一致；教师始终无梯度且权重不变。','- 原始32×128 RGB bicubic协议、优化器、批量、初始化与预算相同。空间尺寸相同不保证HR/LR局部语义完全对齐。','','## 对前一轮判断的修正','', '- TAG seed42相对E3-B有逐图差异信号，但不能由一个种子断言总体方法较差；是否落在均值±SD内不是检验。','- E3-B对E1已有正向点估计，不能称为“毫无证据”，但此前三种子配对区间跨零，尚不支持稳定优势。','- 837张图的分辨力取决于配对错误及词长；没有通用的0.3/0.5pp不可分辨界限。','- 文献TextZoom test与本项目train-derived dev不是同一集合，不能直接用66%开发准确率判断文献差距。','- 结果只用于开发筛选；没有新增测试集推理、增强数据或Base实验。独立测试和更全面来源核查仍属于后续验证。']
    (OUT/'E5-FD五种子开发验证结果.md').write_text('\n'.join(lines)+'\n')
    print(finding,flush=True)

if __name__=='__main__':main()
