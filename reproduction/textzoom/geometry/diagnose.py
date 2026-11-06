"""Input-only development diagnostic; fixed checkpoints, no fitting or test inference."""
import json,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.data import normalize
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.e3_pilot import save,sha
from reproduction.textzoom.geometry.data import NativePairs,grouped_collate

OUT=ROOT/'reproduction/results/textzoom/geometry'

@torch.inference_mode()
def evaluate(model,decoder,mode,view,predictions=None):
    correct=errors=characters=0;rows=[];beg=time.monotonic()
    loader=DataLoader(NativePairs('dev',mode),batch_size=64,shuffle=False,num_workers=4,collate_fn=grouped_collate)
    for batch in loader:
        for group in batch:
            logits=model(group[view].cuda());preds=decode_logits(logits,decoder.character)
            for key,pred,gt,size,shape in zip(group['id'],preds,group['word'],group['native_size'],[group['shape']]*len(preds)):
                p,g=normalize(pred),normalize(gt);e=Levenshtein.distance(g,p);correct+=p==g;errors+=e;characters+=len(g)
                rows.append({'sample_id':key,'prediction':pred,'ground_truth':gt,'correct':p==g,'edits':e,'native_size':size,'input_shape':shape,'view':view})
    assert len(rows)==837
    if predictions:
        with predictions.open('w') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    bins=[]
    for label,low,high in [('ratio<2',0,2),('ratio2-4',2,4),('ratio4-8',4,8),('ratio>=8',8,float('inf'))]:
        items=[r for r in rows if low<=r['native_size'][0]/r['native_size'][1]<high]
        bins.append({'group':label,'images':len(items),'correct':sum(r['correct'] for r in items),'edits':sum(r['edits'] for r in items),'characters':sum(len(normalize(r['ground_truth'])) for r in items)})
    return {'mode':mode,'view':view,'samples':837,'accuracy_percent':100*correct/837,'cer_percent':100*errors/characters,'seconds':time.monotonic()-beg,'aspect_groups':bins}

def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    for name,ck in [('official',ROOT/'weights/tiny/best.pth'),('E1-seed42',ROOT/'reproduction/runs/textzoom/E1-lrft/last.pth')]:
        model,_,dec=ctc_model('tiny',ck);model=model.cuda().eval()
        for mode in ['fixed','ratio','ratio2']:
            for view in (['lr','hr'] if name=='official' else ['lr']):
                r=evaluate(model,dec,mode,view,OUT/f'{name}-{mode}-{view}-dev-predictions.jsonl');r.update(checkpoint=name,checkpoint_sha256=sha(ck));rows.append(r);save(OUT/'input-diagnostic.json',{'status':'running','rows':rows,'scope':'reused dev only; input probes, not method success or external evaluation'});print('INPUT_DIAGNOSTIC',r,flush=True)
        del model;torch.cuda.empty_cache()
    save(OUT/'input-diagnostic.json',{'status':'complete','rows':rows,'scope':'reused dev only; exploratory fixed-checkpoint input probes; not a theoretical upper bound'})
if __name__=='__main__':main()
