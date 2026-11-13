"""Twelve pre-registered, paired runs, limited to two currently idle GPUs."""
import fcntl
import json
import os
import subprocess
import sys
import time

import torch

from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.base_curriculum.train import code_for
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.textzoom.staged_aux.run import tensors_equal

OUT=ROOT/'reproduction/results/textzoom/base-curriculum'
RUN=ROOT/'reproduction/runs/textzoom-base-curriculum'
SETTINGS=[('reverse','base'),('reverse','tiny'),('hr-mr-hr','base'),('forward','base')]
SEEDS=[42,43,44]


def reference(course,seed):
    parent,code={'reverse':('textzoom-order','Order-Reverse'),
                 'hr-mr-hr':('textzoom-endpoint','End-HMH'),
                 'forward':('textzoom-staged-aux','StageAux-S1')}[course]
    return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'


def events(path):
    if not path.exists():return []
    rows=[]
    for line in path.read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:pass
    return rows


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        protected={}
        files=list((ROOT/'reproduction/textzoom').rglob('*.py'))+[ROOT/'reproduction/common.py']
        for course,_ in SETTINGS:
            for seed in SEEDS:
                folder=reference(course,seed)
                for name in ['last.pth','best.pth','config.json','events.jsonl','completed.json','last-dev-predictions.jsonl','best-dev-predictions.jsonl']:
                    files.append(folder/name)
        for size in ['tiny','base']:
            files.extend([ROOT/f'weights/{size}/best.pth',ROOT/f'weights/{size}/config.yml'])
        files.append(ROOT/'reproduction/results/textzoom/data-audit.json')
        for p in sorted(set(files)):
            assert p.exists(),p
            protected[str(p.relative_to(ROOT))]=sha(p)
        save(OUT/'protected.json',protected)
        save(OUT/'protocol.json',dict(registered_at=time.time(),seeds=SEEDS,settings=SETTINGS,new_runs=12,
            question='Does frozen official Base HR -> Tiny LR KD add value above reverse curriculum, HMH and S1? Capacity contrast: reverse Base vs reverse Tiny.',
            selected_before_new_scores=True,student='official Tiny initial weights; same MSR/SGM/supervision/optimizer; unmodified Tiny LR-only inference',
            teachers='official frozen published Base HR; identical KD Tiny HR on reverse; teacher creation restores student CPU/CUDA RNG',
            kd='historical E3-B confidence-normalized K4 MC CTC transcript CE, no frame KL; unchanged one-epoch warmup to1; main LR only',
            supervision='main LR .5 + auxiliary .5; same native LR augmentation and auxiliary course; MR fraction3/16 from existing training-only calibration',
            budget='30 epochs,3900 optimizer steps,16522 training/837 development images; seeds42/43/44; exact main/aux sample hashes verified against original matched-seed course',
            selection='fixed epoch30 Last primary; earliest strict maximum development word accuracy Best auxiliary only',
            primary_comparison='KD-Reverse-Base vs Order-Reverse',
            secondary_comparisons=['KD-Reverse-Base vs KD-Reverse-Tiny','KD-HMH-Base vs End-HMH','KD-S1-Base vs StageAux-S1','each Base candidate vs Order-Reverse'],
            success_rule=dict(cer_mean_improvement_pp_at_least=.3,cer_improved_seeds_at_least=2,word_accuracy_mean_must_not_decrease=True,
                              interpretation='Engineering continuation criterion only, not a significance claim; report paired image/seed intervals and all outcomes.'),
            no_tuning=True,no_estr_or_test_model_selection=True,
            estr='Earlier authorized fixed-checkpoint ESTR test is a separate score-exposed evaluation; no new model selection or automatic inference on it in this queue.',
            gpu_uuids=GPUS,max_parallel=2,source_sha256=sha(ROOT/'reproduction/textzoom/base_curriculum/train.py')))
    guard()


def guard():
    for name,digest in read(OUT/'protected.json').items():
        assert sha(ROOT/name)==digest,'Protected file changed: '+name


def launch(course,teacher,seed,gpu,diagnostic=None,module=None,stage=None):
    folder=RUN/('diagnostics/'+diagnostic if diagnostic else f'{code_for(course,teacher)}-seed{seed}')
    args=[sys.executable,'-u','-m',module or 'reproduction.textzoom.base_curriculum.train','--course',course,'--seed',str(seed),'--output',str(folder)]
    if module is None:args+=['--teacher',teacher]
    if diagnostic:args+=['--smoke-steps','3']
    if stage is not None:args+=['--stage-epoch',str(stage)]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
    log=(ROOT/'logs'/f'base-curriculum-{folder.name}.log').open('a')
    process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return process,log,folder


def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_base_curriculum','-v'],check=True)
    gpu=GPUS[0];checks=[]
    def execute(course,teacher,name,module=None,stage=None):
        s=gpu_state(gpu);assert not s['processes'] and s['memory_mib']<1024
        process,log,folder=launch(course,teacher,42,gpu,name,module,stage)
        try:
            assert process.wait()==0,'Diagnostic failed: '+name
        finally:log.close()
        return folder
    old=execute('reverse','none','old-reverse',module='reproduction.textzoom.order_controls.train')
    new=execute('reverse','none','new-reverse')
    a=torch.load(old/'last.pth',map_location='cpu',weights_only=False)
    b=torch.load(new/'last.pth',map_location='cpu',weights_only=False)
    for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']:
        assert tensors_equal(a[k],b[k]),'No-KD path changed: '+k
    del a,b
    checks.append(dict(no_kd_reverse_exact_model_optimizer_scheduler_rng=True))
    # The new forward/Tiny path must retain the historical S2 phase1 trajectory.
    new=execute('forward','tiny','tiny-s1')
    old=ROOT/'reproduction/runs/textzoom-staged-aux/diagnostics/phase1-True'
    a=torch.load(old/'last.pth',map_location='cpu',weights_only=False)
    b=torch.load(new/'last.pth',map_location='cpu',weights_only=False)
    for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']:
        assert tensors_equal(a[k],b[k]),'Tiny KD trajectory changed: '+k
    del a,b
    checks.append(dict(tiny_forward_matches_historical_S2=True))
    for stage in [1,11,21]:
        folder=execute('reverse','base','base-stage'+str(stage),stage=stage)
        done=read(folder/'completed.json');ev=events(folder/'events.jsonl')
        assert done['teacher_unchanged'] and done['student_updated'] and done['inference_parameters']==5128255
        assert any(r['event']=='gradient_check' and r['kd_encoder_grad_norm']>0 for r in ev)
        assert all(not r.get('infeasible_ids',[]) for r in ev if r['event']=='transfer_epoch')
        checks.append(dict(stage=stage,base_teacher_frozen=True,kd_reaches_encoder=True,student_updated=True))
    save(OUT/'preflight.json',dict(status='passed',checks=checks,unit_tests=3))


def status(state,active=None,error=None):
    active=active or {};jobs=[]
    for seed in SEEDS:
        for course,teacher in SETTINGS:
            code=code_for(course,teacher);folder=RUN/f'{code}-seed{seed}'
            ev=events(folder/'events.jsonl');last=ev[-1] if ev else {}
            done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
            key=(course,teacher,seed)
            jobs.append(dict(code=code,course=course,teacher=teacher,seed=seed,
                status='complete' if done else 'training' if key in active else 'pending',gpu=active.get(key),
                epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else None))
    save(OUT/'progress.json',dict(status=state,jobs=jobs,error=error,updated=time.time(),max_parallel=2))


def audit(course,teacher,seed):
    folder=RUN/f'{code_for(course,teacher)}-seed{seed}';ref=reference(course,seed)
    done,cfg=read(folder/'completed.json'),read(folder/'config.json')
    assert done['global_step']==3900 and done['epochs']==30 and not done['smoke']
    assert done['exposures']==done['primary_real_lr_samples']==495660 and done['supervised_views']==991320
    assert done['teacher_unchanged'] and done['student_updated'] and done['inference_parameters']==5128255
    assert cfg['student_initial_sha256']==read(ref/'config.json')['student_initial_sha256']
    ev=events(folder/'events.jsonl');original=events(ref/'events.jsonl')
    ep=[r for r in ev if r['event']=='transfer_epoch'];re=[r for r in original if r['event']=='transfer_epoch']
    assert len(ep)==len(re)==30
    for key in ['samples','sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256']:
        assert [r[key] for r in ep]==[r[key] for r in re],key
    assert [sorted(r['infeasible_ids']) for r in ep]==[sorted(r['infeasible_ids']) for r in re],'CTC infeasible IDs differ from original course'
    assert [r['lr'] for r in ev if r['event']=='train']==[r['lr'] for r in original if r['event']=='train']
    val=[r for r in ev if r['event']=='validation'];assert len(val)==30
    save(OUT/f'audit-{folder.name}.json',dict(status='passed',teacher_frozen=True,student_updated=True,
         matched_initialization_order_augmentation_auxiliary_inputs_lr=True,ctc_infeasible_ids_match_reference=True,
         infeasible_counts_per_epoch=[len(r['infeasible_ids']) for r in ep],
         primary_real_lr_steps=3900,inference_parameters=5128255,reference=str(ref.relative_to(ROOT))))


def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        active={};pending=[(c,t,s) for s in SEEDS for c,t in SETTINGS];gpu_checks=[]
        try:
            status('checking')
            if not (OUT/'preflight.json').exists():preflight()
            guard()
            while pending or active:
                for job,(process,log,gpu) in list(active.items()):
                    if process.poll() is None:continue
                    log.close();del active[job]
                    if process.returncode:raise RuntimeError(str(job)+' failed; see log')
                    audit(*job)
                used={item[2] for item in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in used:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>=1024 or state['utilization_percent']>5:continue
                    job=pending.pop(0);folder=RUN/f'{code_for(job[0],job[1])}-seed{job[2]}'
                    if (folder/'completed.json').exists():audit(*job);continue
                    gpu_checks.append(state|dict(job=job));save(OUT/'gpu-checks.json',gpu_checks)
                    process,log,_=launch(*job,gpu);active[job]=(process,log,gpu)
                status('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(10)
            guard();status('analyzing')
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.base_curriculum.analyze'],cwd=ROOT,env=env,check=True)
            release=[gpu_state(g) for g in GPUS];save(OUT/'gpu-release.json',release)
            assert all(not r['processes'] for r in release),'GPU still has a process; inspect before claiming release'
            guard();status('complete')
        except Exception as e:
            status('failed',{k:v[2] for k,v in active.items()},str(e));raise


if __name__=='__main__':main()
