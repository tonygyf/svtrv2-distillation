"""Posthoc frozen probes: separate soft length fitting from hard transcription."""
import fcntl
import gzip
import json
import statistics
import time
import torch
from reproduction.analysis import error_attribution_probe as shared
from reproduction.textzoom.moment_kd.run import ROOT,RUN,OUT,SEEDS,CODE,guard,events
from reproduction.textzoom.e3_pilot import save,sha
from reproduction.textzoom.order_controls.run import GPUS,gpu_state


def rows(path):return {r['sample_id']:r for r in map(json.loads,gzip.open(path,'rt'))}


def main():
    target=OUT/'posterior-probes';target.mkdir(parents=True,exist_ok=True)
    old=shared.OUT
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=gpu_state(GPUS[0]);assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<5
        guard();torch.set_num_threads(2);batches=shared.input_batches();shared.OUT=target;jobs=[]
        for dataset,view in [('dev','lr'),('estr','native')]:
            for seed in SEEDS:
                path=RUN/f'{CODE}-seed{seed}'
                expected=path/'last-dev-predictions.jsonl' if dataset=='dev' else ROOT/f'reproduction/results/estr/moment-kd-20261113/{CODE}-seed{seed}-predictions.jsonl'
                jobs.append(dict(dataset=dataset,code=CODE,seed=seed,size='tiny',view=view,checkpoint=str((path/'last.pth').relative_to(ROOT)),expected=str(expected.relative_to(ROOT))))
        hashes={j['checkpoint']:sha(ROOT/j['checkpoint']) for j in jobs}
        save(target/'protocol.json',dict(posthoc=True,no_training=True,no_selection=True,jobs=jobs,protected_checkpoints=hashes,created_at=time.time()))
        for job in jobs:shared.probe(job,batches)
        summaries=[]
        for dataset,view,tview in [('dev','lr','hr'),('estr','native','native')]:
            teacher=rows(old/f'{dataset}-Teacher-base-seedNone-{tview}.jsonl.gz')
            for seed in SEEDS:
                for code,parent in [('KD-Reverse-Base',old),(CODE,target)]:
                    values=rows(parent/f'{dataset}-{code}-seed{seed}-{view}.jsonl.gz');assert values.keys()==teacher.keys()
                    summaries.append(dict(dataset=dataset,code=code,seed=seed,
                        teacher_expected_length=statistics.mean(r['expected_collapsed_length'] for r in teacher.values()),
                        student_expected_length=statistics.mean(r['expected_collapsed_length'] for r in values.values()),
                        teacher_student_expected_length_mae=statistics.mean(abs(values[k]['expected_collapsed_length']-teacher[k]['expected_collapsed_length']) for k in values),
                        blank_mean=statistics.mean(r['blank_mean'] for r in values.values()),
                        blank_argmax_fraction=statistics.mean(r['blank_argmax_fraction'] for r in values.values())))
        trajectories=[]
        for seed in SEEDS:
            for r in events(RUN/f'{CODE}-seed{seed}/events.jsonl'):
                if r['event']!='transfer_epoch':continue
                trajectories.append(dict(seed=seed,epoch=r['epoch'],moment_loss=r['moment_loss'],student_expected_length=r['student_expected_length'],teacher_expected_length=r['teacher_expected_length']))
        save(target/'summary.json',dict(status='complete',rows=summaries,training_moments=trajectories,no_training=True,no_selection=True,historical_predictions_exact=True))
        report=OUT/'中文新损失报告.md';text=report.read_text().split('\n## 后验诊断')[0]
        text+='\n## 后验诊断（训练后只读，不据此继续调参）\n\n| 集合 | 模型 | 学生期望长度 | HR教师期望长度 | 逐图期望长度MAE | 帧blank均值% |\n|---|---|---:|---:|---:|---:|\n'
        for dataset in ['dev','estr']:
            for code in ['KD-Reverse-Base',CODE]:
                subset=[r for r in summaries if r['dataset']==dataset and r['code']==code]
                text+=f"| {dataset} | {code} | {statistics.mean(r['student_expected_length'] for r in subset):.4f} | {statistics.mean(r['teacher_expected_length'] for r in subset):.4f} | {statistics.mean(r['teacher_student_expected_length_mae'] for r in subset):.4f} | {100*statistics.mean(r['blank_mean'] for r in subset):.3f} |\n"
        text+='\n六次冻结推理与已保存的逐样本预测字符串精确一致。长度矩只控制完整CTC路径分布的软统计量，不等价于控制贪心路径、字符位置或完整词识别。训练期长度损失下降也不能作为开发/测试收益证据。即使软目标拟合改善、硬转写恶化，也只能说明这个替代目标不足，不能推出所有长度信息或旧KD无用。\n'
        report.write_text(text)
        for p,h in hashes.items():assert sha(ROOT/p)==h
        guard();save(target/'completed.json',dict(status='complete',no_training=True,probes=6,gpu_released=not gpu_state(GPUS[0])['processes']))


if __name__=='__main__':main()
