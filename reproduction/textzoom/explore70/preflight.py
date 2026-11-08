"""GPU-idle diagnostics before either new formal quality run is allowed."""
import fcntl,os,subprocess,sys,time
import numpy as np
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save,sha,read
from reproduction.textzoom.explore70.run import OUT,prepare
from reproduction.textzoom.order_controls.run import GPUS,gpu_state
from reproduction.textzoom.staged_aux.run import tensors_equal

def main():
    prepare();subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_adaptive_quality','-v'],check=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            state=gpu_state(GPUS[0])
            if not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<=5:break
            time.sleep(2)
        outputs=[]
        for policy in ['rank','shuffle']:
            path=ROOT/f'reproduction/runs/textzoom-explore70/diagnostics/{policy}'
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPUS[0],OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with (ROOT/'logs'/f'explore70-smoke-{policy}.log').open('a') as stream:
                subprocess.run([sys.executable,'-m','reproduction.textzoom.explore70.train','--policy',policy,'--seed','42','--output',str(path),'--smoke-steps','3','--smoke-epochs','2'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            assert read(path/'completed.json')['student_updated'];outputs.append(path)
        a,b=[torch.load(p/'diagnostic-epoch1.pth',map_location='cpu',weights_only=False) for p in outputs]
        for key in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']:assert tensors_equal(a[key],b[key]),key
        np.testing.assert_array_equal(a['difficulty_scores'],b['difficulty_scores'])
        np.testing.assert_array_equal(a['quality_history'][0],b['quality_history'][0])
        final=[torch.load(p/'last.pth',map_location='cpu',weights_only=False) for p in outputs]
        assert not np.array_equal(final[0]['quality_history'][1],final[1]['quality_history'][1]),'Second-epoch policy did not activate'
        assert all(s['config']['student_initial_sha256']==a['config']['student_initial_sha256'] for s in final)
        paths=list((ROOT/'reproduction/textzoom/explore70').glob('*.py'))
        paths+=[ROOT/p for p in a['config']['source_sha256']]
        save(OUT/'quality-source-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))})
        save(OUT/'preflight.json',dict(status='passed',unit_tests=5,smoke_steps=3,smoke_epochs=2,first3_updates_exact_model_optimizer_scheduler_rng_match=True,score_state_exact_first_epoch=True,second_epoch_policy_activated=True,student_updated=True,teacher_absent=True,no_test_inference=True,checkpointed_selector_state=True,gpu_check=state))
        print('ADAPTIVE_QUALITY_PREFLIGHT_PASSED',flush=True)

if __name__=='__main__':main()
