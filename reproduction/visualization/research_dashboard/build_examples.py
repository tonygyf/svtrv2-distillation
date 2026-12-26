"""Export four archived SVTRv2 sample views with real greedy CTC traces."""
import base64
import io
import json
import re
from pathlib import Path

import torch
from reproduction.common import ROOT
from reproduction.textzoom.aligned.components import official_components, OfficialPairs
from reproduction.textzoom.data import image, normalize
from reproduction.textzoom.evaluate import decode_logits

HERE = Path(__file__).resolve().parent
BASE = ROOT/'reproduction/runs/textzoom-visual-neck-20261117/baseline-seed42'


def photo(im):
    buf = io.BytesIO()
    im.save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model,_,decoder,_ = official_components()
    weights = torch.load(BASE/'last.pth',map_location='cpu',weights_only=False)['state_dict']
    model.load_state_dict({k.removeprefix('base.'):v for k,v in weights.items()},strict=True)
    model.eval()
    data = OfficialPairs('dev',augment=False)
    archived = [json.loads(line) for line in (BASE/'last-dev-predictions.jsonl').read_text().splitlines()]
    by_id = {row['sample_id']:row for row in archived}

    def key(source,row):
        return f"{source}/{row['index']:09d}"

    selected = {}
    for source,row in data.items:
        record = by_id[key(source,row)]
        label = normalize(row['word'])
        if record['correct'] and 4 <= len(label) <= 6 and label.isalpha():
            selected.setdefault('short',(source,row))
        if not record['correct'] and 5 <= len(label) <= 9:
            selected.setdefault('blur',(source,row))
        if record['correct'] and len(label)>=11:
            selected.setdefault('long',(source,row))
        if record['correct'] and label.isalpha() and re.search(r'(.)\1',label):
            selected.setdefault('repeat',(source,row))
    assert set(selected)=={'short','blur','long','repeat'}
    captured = {}

    def capture(label):
        def hook(_module,_input,value):
            size = value[1] if isinstance(value,tuple) else None
            value = value[0] if isinstance(value,tuple) else value
            value = value.float()
            # Feature grids use per-image RMS over channels.
            if value.ndim==4:
                grid=value.square().mean(dim=1).sqrt()
            elif size is not None:
                grid=value.square().mean(dim=-1).sqrt().reshape(1,*size)
            else:
                grid=value[0].square().mean(dim=-1).sqrt()[None,None]
            grid=torch.nn.functional.adaptive_avg_pool2d(grid,(min(grid.shape[-2],12),min(grid.shape[-1],40)))
            scale=(grid.max()-grid.min()).clamp_min(1e-7)
            captured[label]=((grid[0]-grid.min())/scale*255).round().int().tolist()
        return hook

    for name,module in [('stem',model.encoder.pope),*((f'stage{i}' if i<3 else 'grid',s) for i,s in enumerate(model.encoder.stages))]:
        module.register_forward_hook(capture(name))

    def sequence(_module,args):
        capture('head')(_module,None,args[0])

    model.decoder.ctc_decoder.fc.register_forward_pre_hook(sequence)
    ids = {key(s,row):i for i,(s,row) in enumerate(data.items)}
    examples={}
    for name,(src,row) in selected.items():
        index=ids[key(src,row)]
        pair=data[index]
        variants={}
        for view in ('lr','hr'):
            captured.clear()
            probabilities=model(pair[view][None])
            token_p,token_ids=probabilities[0].max(-1)
            raw=[decoder.character[i] if i else '' for i in token_ids.tolist()]
            output=decode_logits(probabilities,decoder.character)[0]
            assert view!='lr' or output==by_id[key(src,row)]['prediction']
            native=image(src,row['index'],view)
            variants[view]=dict(image=photo(native),native=list(native.size),resize=list(pair[view].shape[-2:][::-1]),
                frames=raw,probability=[round(float(x),4) for x in token_p],prediction=output,maps=dict(captured))
        examples[name]=dict(target=row['word'],id=key(src,row),views=variants)
    out=HERE/'static'/'svtr-examples.json'
    out.write_text(json.dumps(examples,ensure_ascii=False,separators=(',',':')))
    print({k:(v['id'],v['target'],v['views']['lr']['prediction']) for k,v in examples.items()})


if __name__=='__main__':
    main()
