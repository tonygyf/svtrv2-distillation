"""Read-only functional knockouts of trained single-LR Tiny checkpoints."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.visual_neck.model import NeckRecognizer
from reproduction.textzoom.train import digest
from reproduction.textzoom.e3_pilot import save,sha
from openrec.modeling.encoders.svtrv2_lnconv_two33 import ConvBlock,Block

OUT=ROOT/'reproduction/results/textzoom/module-audit'


def interventions(model,detailed):
    encoder=model.base.encoder
    blocks=[(f'base.encoder.{name}',m) for name,m in encoder.named_modules() if isinstance(m,(ConvBlock,Block))]
    local=[(n+'.mixer','zero') for n,b in blocks if isinstance(b,ConvBlock)]
    global_=[(n+'.mixer','zero') for n,b in blocks if isinstance(b,Block)]
    ffn=[(n+'.mlp','zero') for n,b in blocks]
    norms=[(n+'.'+key,'identity') for n,b in blocks for key in ('norm1','norm2')]
    transitions=[(f'base.encoder.{n}','center') for n,m in encoder.named_modules() if n.endswith('downsample.conv')]
    transition_norm=[(f'base.encoder.{n}','identity') for n,m in encoder.named_modules() if n.endswith('downsample.norm')]
    bn=[(f'base.encoder.{n}','identity') for n,m in encoder.named_modules() if isinstance(m,torch.nn.BatchNorm2d)]
    head='base.decoder.ctc_decoder.'
    cases=[('baseline',[]),('local_all',local),('global_all',global_),('ffn_all',ffn),
           ('block_norm_all',norms),('transition_spatial_center',transitions),('transition_norm_all',transition_norm),
           ('stem_bn_all',bn),('head_width_attention',[(head+'w_atten_block.attn','zero')]),
           ('head_height_uniform',[(head+'fc_kv','uniform_height')]),
           ('head_norms',[(head+'w_atten_block.norm1','identity'),(head+'w_atten_block.norm2','identity')])]
    if detailed:
        for family,entries in [('local',local),('global',global_),('ffn',ffn),('norm',norms)]:
            for path,operation in entries:cases.append((family+'__'+path,[(path,operation)]))
    return cases


@contextmanager
def knockout(model,items):
    handles=[]
    try:
        for path,operation in items:
            module=model.get_submodule(path)
            def hook(m,args,output,op=operation):
                if op=='zero':return torch.zeros_like(output)
                if op=='identity':return args[0]
                if op=='uniform_height':
                    key,value=output.chunk(2,-1)
                    return torch.cat([torch.zeros_like(key),value],-1)
                if op=='center':
                    mask=torch.zeros_like(m.weight);mask[:,:,m.kernel_size[0]//2,m.kernel_size[1]//2]=1
                    return F.conv2d(args[0],m.weight*mask,m.bias,m.stride,m.padding,m.dilation,m.groups)
                raise ValueError(op)
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:handle.remove()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--detailed',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    # Cache exactly the unchanged Dev837 loader output; no augmentations or test images.
    loader=DataLoader(OfficialPairs('dev'),batch_size=128,num_workers=2,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    cache=[]
    for groups in loader:
        for group in groups:
            group['lr']=group['lr'].cuda();cache.append([group])
    for seed in a.seeds:
        folder=OUT/f'seed{seed}';folder.mkdir(exist_ok=True)
        checkpoint=ROOT/f'reproduction/runs/textzoom-visual-neck-20261117/baseline-seed{seed}/last.pth'
        seed_everything(seed);base,_,decoder,_=official_components()
        model=NeckRecognizer(base,'baseline',seed).cuda().eval()
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['state_dict'],strict=True);expected=state['config'];del state
        before=digest(model);rows=[]
        cases=interventions(model,a.detailed)
        for index,(name,items) in enumerate(cases):
            start=time.monotonic();prediction=folder/f'{name.replace(".","_")}-predictions.jsonl'
            try:
                with knockout(model,items):
                    # The exact existing evaluation implementation also checks all 837 IDs.
                    metric=evaluate(model,decoder,cache,prediction)
                row=dict(name=name,status='complete',metrics=metric,interventions=items,seconds=time.monotonic()-start)
            except (RuntimeError,FloatingPointError) as error:
                row=dict(name=name,status='failed',error=str(error),interventions=items)
            rows.append(row)
            save(folder/'progress.json',dict(seed=seed,completed=index+1,total=len(cases),latest=row))
            print(json.dumps(dict(seed=seed,index=index+1,total=len(cases),**row)),flush=True)
        assert digest(model)==before,'Audit changed trained tensors'
        reference=json.loads((checkpoint.parent/'completed.json').read_text())['last']
        assert rows[0]['status']=='complete' and rows[0]['metrics']==reference,'Baseline failed exact reproduction'
        save(folder/'results.json',dict(seed=seed,checkpoint_sha256=sha(checkpoint),source_sha256=sha(Path(__file__)),
             checkpoint_config=expected,weights_unchanged=True,rows=rows,
             interpretation='Immediate dependence under inference knockout; not retrained deletion causality; Dev837 only'))


if __name__=='__main__':main()
