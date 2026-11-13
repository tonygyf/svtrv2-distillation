"""Compare three actual optimizer steps, dp=0, single vs duplicated LR."""
import copy,fcntl,json
import torch
from torch.utils.data import DataLoader
from openrec.modeling.common import DropPath
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,GeometryBatchSampler,collate,optimizer_for
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import save
from reproduction.textzoom.order_controls.run import gpu_state

OUT=ROOT/'reproduction/results/textzoom/drop-path-factorial'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=gpu_state('GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309')
        assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<5
        seed_everything(42);torch.set_num_threads(2)
        a,objective,decoder,cfg=official_components();a=a.cuda().train()
        for module in a.modules():
            if isinstance(module,DropPath):module.drop_prob=0.
        b=copy.deepcopy(a).train()
        oa,sa=optimizer_for(a,cfg,30,130);ob,sb=optimizer_for(b,cfg,30,130)
        data=OfficialPairs('train',seed=42);data.epoch=1;sampler=GeometryBatchSampler(data.items,43)
        loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(43))
        rows=[]
        for step,groups in enumerate(loader,1):
            n=sum(len(g['id']) for g in groups);tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
            oa.zero_grad(set_to_none=True);ob.zero_grad(set_to_none=True)
            for g in groups:
                x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
                _,la,_,_=supervised_loss(a,objective,cfg,x,labels,n,tokens);la.backward()
                for _ in range(2):
                    _,lb,_,_=supervised_loss(b,objective,cfg,x,labels,n,tokens);(.5*lb).backward()
            ga={k:p.grad.detach().clone() for k,p in a.named_parameters() if p.grad is not None}
            gb={k:p.grad.detach().clone() for k,p in b.named_parameters() if p.grad is not None};assert ga.keys()==gb.keys()
            gradmax=max(float((ga[k]-gb[k]).abs().max()) for k in ga)
            torch.nn.utils.clip_grad_norm_(a.parameters(),5,error_if_nonfinite=True);torch.nn.utils.clip_grad_norm_(b.parameters(),5,error_if_nonfinite=True)
            oa.step();ob.step();sa.step();sb.step()
            ap=dict(a.named_parameters());bp=dict(b.named_parameters());assert ap.keys()==bp.keys()
            diffs={k:float((ap[k]-bp[k]).abs().max()) for k in ap}
            key=max(diffs,key=diffs.get)
            ba=dict(a.named_buffers());bb=dict(b.named_buffers());bn={k:float((ba[k].float()-bb[k].float()).abs().max()) for k in ba if 'running_' in k or 'num_batches_tracked' in k}
            rows.append(dict(step=step,samples=n,sample_ids=[i for g in groups for i in g['id']],gradient_max_abs=gradmax,parameter_max_abs=diffs[key],worst_parameter=key,bn_buffer_max_abs=max(bn.values()),bn_buffer_differences=bn))
            if step==3:break
        result=dict(status='complete',seed=42,steps=rows,precision='actual BF16 autocast; AdamW optimizer; same 3 logical batches and initialization; no checkpoint writes',
            exact_equal=all(r['parameter_max_abs']==0 for r in rows),max_parameter_abs=max(r['parameter_max_abs'] for r in rows),max_gradient_abs=max(r['gradient_max_abs'] for r in rows),
            warning='Duplicate-LR changes BN running buffers even when parameters/gradients match; numerical match over three steps does not establish a training mechanism.')
        save(OUT/'three-step-diagnostic.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
