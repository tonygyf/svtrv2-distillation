"""Wait for an unused lane, GPU-smoke alternatives, then release the fixed queue."""
import json
from pathlib import Path
import subprocess
import time
from .run import ROOT,OUT,NEW,GPUS,save
METHODS=('freq','fusion','glyph','glyph_aux')


def main():
    begin=time.time();lane=None
    while time.time()-begin<7200:
        state=json.loads((OUT/'queue-status.json').read_text())
        occupied={r['lane'] for r in state.get('active',[])}
        if not any(job[0]=='old' for job in state.get('pending',[])):
            for i,uuid in enumerate(GPUS):
                if i in occupied:continue
                raw=subprocess.check_output(['nvidia-smi',f'--id={uuid}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                memory,util=map(int,raw.replace(' ','').strip().split(','))
                if memory<2048 and util<10:lane=i;break
        if lane is not None:break
        time.sleep(10)
    if lane is None:raise RuntimeError('No unused GPU lane for preflight')
    container='svtrv2-structure-20261116' if lane<2 else 'svtrv2-structure-gpu3-20261117'
    prefix=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane if lane<2 else 0}','-e','OMP_NUM_THREADS=2',container,'python','-u']
    hashes=[]
    for method in METHODS:
        folder=NEW/'diagnostics'/method
        if not (folder/'completed.json').exists():
            cmd=prefix+['-m','reproduction.textzoom.visual_branches.train','--method',method,'--seed','42','--smoke-steps','3','--output',str(folder.relative_to(ROOT))]
            log=ROOT/'logs'/f'visual-branches-smoke-{method}.log'
            with log.open('w') as stream:result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                save(OUT/'preflight-failed.json',dict(method=method,log=str(log),returncode=result.returncode));raise RuntimeError(str(log))
        completed=json.loads((folder/'completed.json').read_text());assert completed['student_updated'] and completed['global_step']==3
        events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
        record=next(r for r in events if r['event']=='transfer_epoch')
        hashes.append((record['sample_order_sha256'],record['augmented_input_sha256'],record['infeasible_ids']))
        assert all(r['neck_grad_norm']>0 for r in events if r['event']=='train')
    assert all(x==hashes[0] for x in hashes),'Alternative input mismatch'
    save(OUT/'smoke-checks.json',dict(methods=METHODS,all_steps=3,input_hashes_match=True,student_updated=True,neck_gradients_nonzero=True,lane=lane))
    # Creating protocol.json is the queue's sole release signal, after all checks.
    script="""from reproduction.textzoom.visual_branches.train import source_hashes,OUT\nfrom reproduction.textzoom.e3_pilot import save,sha\nfrom reproduction.common import ROOT\nfrom reproduction.textzoom.visual_branches.glyph import FONT_HASH\nsave(OUT/'protocol.json',dict(source_sha256=source_hashes(),methods=['freq','fusion','glyph','glyph_aux'],seeds=[42],epochs=30,steps=3900,max_gpus=3,reserved_gpu=0,canonical_font_sha256=FONT_HASH,pretrained_sha256=sha(ROOT/'weights/tiny/best.pth'),selection='fixed Last, exposed Dev837 exploration; report all; no Test/ESTR; no automatic further variants'))\n"""
    subprocess.run(prefix+['-c',script],cwd=ROOT,check=True)
    save(OUT/'preflight-complete.json',dict(lane=lane,elapsed_seconds=time.time()-begin,formal_queue_released=True))

if __name__=='__main__':main()
