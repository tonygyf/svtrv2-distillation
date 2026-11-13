"""Calibrate the optional KL once on one training batch and an existing E1 Last."""
import hashlib,torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.drop_path.consistency_loss import symmetric_kl
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.train import digest

OUT=ROOT/'reproduction/results/textzoom/drop-path-factorial'


def main():
    if (OUT/'consistency-calibration.json').exists():return
    protocol=read(OUT/'consistency-protocol.json');assert protocol['batch_count']==1
    seed_everything(protocol['calibration_seed']);torch.set_num_threads(2)
    model,objective,decoder,cfg=official_components()
    checkpoint=ROOT/'reproduction/runs/textzoom-aligned/Aligned-E1-seed42/last.pth'
    original_sha=sha(checkpoint);payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(payload['state_dict'],strict=True);del payload
    model=model.cuda().train();initial=digest(model)
    buffers=[(v,v.clone()) for v in model.buffers()]
    data=OfficialPairs('train',seed=protocol['calibration_seed']);sampler=GeometryBatchSampler(data.items,protocol['calibration_seed']+1)
    loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(protocol['calibration_seed']+1))
    groups=next(iter(loader));n=sum(len(g['id']) for g in groups);assert n==128
    tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups);ctc=kl=0.
    with torch.no_grad():
        for g in groups:
            x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
            a,_,ca,_=supervised_loss(model,objective,cfg,x,labels,n,tokens)
            b,_,cb,_=supervised_loss(model,objective,cfg,x,labels,n,tokens)
            kl+=float(symmetric_kl(a['ctc_pred'],b['ctc_pred']).sum()/n)
            ctc+=float(.5*cfg['Loss']['ctc_weight']*(ca+cb))
        for value,original in buffers:value.copy_(original)
    weight=.1*ctc/kl;assert 0<weight<1e6 and torch.isfinite(torch.tensor(weight))
    assert sha(checkpoint)==original_sha and digest(model)==initial
    ids=[i for g in groups for i in g['id']]
    save(OUT/'consistency-calibration.json',dict(weight=weight,calibration_seed=protocol['calibration_seed'],batch_size=n,
        training_ids=ids,training_ids_sha256=hashlib.sha256(('\n'.join(ids)).encode()).hexdigest(),
        e1_checkpoint=str(checkpoint.relative_to(ROOT)),e1_checkpoint_sha256=original_sha,
        weighted_ctc=ctc,symmetric_kl=kl,initial_kl_to_ctc_ratio=weight*kl/ctc,
        no_optimizer_update=True,train_only=True,no_dev_or_test=True,
        note='10% of the actual CTC contribution after official ctc_weight=0.1, averaged over two views; one batch and one fixed lambda for all seeds.'))
    print('CONSISTENCY_CALIBRATED',weight,flush=True)


if __name__=='__main__':main()
