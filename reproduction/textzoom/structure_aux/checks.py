"""Training gates: exact off-control, gradients, all official MSR shapes and export."""
import json
from pathlib import Path
import torch
from reproduction.common import ROOT
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import save,read
from reproduction.textzoom.structure_aux.head import StructureHead


def main():
    root=ROOT/'reproduction/runs/textzoom-structure-20261116/diagnostics'
    baseline=torch.load(root/'baseline/last.pth',map_location='cpu',weights_only=False)
    zero=torch.load(root/'edge-zero/last.pth',map_location='cpu',weights_only=False)
    delta=max(float((v-zero['state_dict'][k]).abs().max()) for k,v in baseline['state_dict'].items())
    assert delta==0,'Inactive head changed training parameters or buffers'
    for bg,zg in zip(baseline['optimizer']['param_groups'],zero['optimizer']['param_groups']):
        for bi,zi in zip(bg['params'],zg['params']):
            bs,zs=baseline['optimizer']['state'][bi],zero['optimizer']['state'][zi]
            assert bs.keys()==zs.keys()
            assert all(torch.equal(v,zs[k]) if torch.is_tensor(v) else v==zs[k] for k,v in bs.items())
    model,_,_,_=official_components();model.load_state_dict(baseline['state_dict'],strict=True);model.cuda().eval()
    capture={};handle=model.encoder.register_forward_hook(lambda m,i,o:capture.update(feature=o))
    head=StructureHead().cuda().eval();shapes=[]
    with torch.inference_mode():
        for h,w in ((64,64),(48,96),(40,112),(32,128),(32,384)):
            x=torch.zeros(2,3,h,w,device='cuda');before=model(x);features=capture.pop('feature');edge=head(features)
            after=model(x);capture.clear()
            assert torch.equal(before,after) and edge.shape==(2,1,h//8,w//4)
            shapes.append(dict(input=[h,w],feature=list(features.shape),T=before.shape[1]))
    handle.remove()
    events=[json.loads(x) for x in (root/'edge-active/events.jsonl').read_text().splitlines()]
    check=next(r for r in events if r['event']=='gradient_diagnostic')
    assert check['auxiliary_norm']>0
    for folder in ('edge-active','dctc'):
        assert read(root/folder/'completed.json')['student_updated']
    report=dict(off_parameter_buffer_max_difference=delta,off_original_optimizer_states_exact=True,
        head_parameter_count=sum(p.numel() for p in head.parameters()),auxiliary_gradient=check,
        strict_official_checkpoint_load=True,inference_logits_unchanged=True,shapes=shapes,
        all_smokes_student_updated=True)
    save(ROOT/'reproduction/results/textzoom/structure-aux/smoke-checks.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
