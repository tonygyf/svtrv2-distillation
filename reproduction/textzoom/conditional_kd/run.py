"""One complete pilot, existing controls reused, no search or test evaluation."""
import fcntl
import os
import subprocess
import sys
import time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.order_controls.run import GPUS,gpu_state
from reproduction.textzoom.base_curriculum.run import events
from reproduction.textzoom.moment_kd.run import guard as historical_guard

OUT=ROOT/'reproduction/results/textzoom/conditional-kd'
RUN=ROOT/'reproduction/runs/textzoom-conditional/Select-Reverse-Base-seed42'
CODE='Select-Reverse-Base'


def guard():
    historical_guard()
    for p,h in read(OUT/'protocol.json')['sources'].items():assert sha(ROOT/p)==h,p


def progress(status,error=None,gpu=None):
    rows=events(RUN/'events.jsonl');last=rows[-1] if rows else {}
    save(OUT/'progress.json',dict(status=status,code=CODE,seed=42,epoch=last.get('epoch',0),step=last.get('step',0),gpu=gpu,error=error,updated=time.time()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        save(OUT/'protocol.json',dict(registered_at=time.time(),new_formal_runs=1,seed=42,epochs=30,steps=3900,
            course='Reverse LR10/MR10/HR10; main real LR always present',teacher='frozen official Base HR',student='unchanged official Tiny with MSR/SGM',
            selection='for each of the existing K4 sampled teacher transcripts, accept iff token edit distance to the training GT is strictly lower than that of the current student greedy transcript; detached binary selection',
            loss='same old per-transcript NLL/length, confidence weights, K4 denominator, logical confidence denominator and warmup; no renormalization by accepted mass',
            differences_from_history='E3-A gated whole images by teacher greedy correctness; TAG used sequence-probability advantage; this selects actual sampled targets by hard edit improvement over the current student',
            budget='one seed42 pilot only; no hyperparameter search, no new length terms, no automatic extra variants or seeds',
            decision='promising only if fixed Last CER improves >=0.3pp over same-seed noKD Reverse and word accuracy does not decline; also report old Base KD; single seed does not prove stability',
            limits=['GT used only from training labels; no access to Dev labels during optimization.','Selection lowers effective KD strength, so an improvement would not isolate conditional selection from reduced KD budget.','Tokenized training-label comparison differs from normalized scoring; no gate tuned on Dev.'],
            no_test_or_estr_evaluation=True,sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'reproduction/textzoom/conditional_kd').glob('*.py') if p.name in ['train.py','loss.py']}))
    guard()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not (RUN/'completed.json').exists():
                while True:
                    available=[g for g in GPUS if (lambda s:not s['processes'] and s['memory_mib']<1024 and s['utilization_percent']<5)(gpu_state(g))]
                    if available:break
                    progress('waiting');time.sleep(10)
                gpu=available[0];save(OUT/'gpu-check.json',gpu_state(gpu))
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
                with (ROOT/'logs/conditional-kd-seed42.log').open('a') as log:
                    process=subprocess.Popen([sys.executable,'-u','-m','reproduction.textzoom.conditional_kd.train','--course','reverse','--teacher','base','--seed','42','--output',str(RUN)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    while process.poll() is None:progress('training',gpu=gpu);time.sleep(10)
                    assert process.returncode==0,'See logs/conditional-kd-seed42.log'
            done=read(RUN/'completed.json')
            assert done['epochs']==30 and done['global_step']==3900 and done['teacher_unchanged'] and done['student_updated']
            guard();progress('analyzing')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.conditional_kd.analyze'],cwd=ROOT,check=True)
            save(OUT/'gpu-release.json',dict(states=[gpu_state(g) for g in GPUS],completed=True))
            guard();progress('complete')
        except Exception as e:progress('failed',str(e));raise


if __name__=='__main__':main()
