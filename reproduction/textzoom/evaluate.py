"""TextZoom paired HR/LR evaluation with per-image predictions and real coverage."""
import argparse,hashlib,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize

def decode_logits(logits,chars):
    ids=logits.argmax(-1).cpu().tolist();out=[]
    for path in ids:
        out.append(''.join(chars[c] for i,c in enumerate(path) if c and (i==0 or path[i-1]!=c)))
    return out
@torch.inference_mode()
def evaluate(model,decode,partition,view,output_predictions=None):
    ds=Pairs(partition);loader=DataLoader(ds,batch_size=128,num_workers=4,shuffle=False)
    correct=errors=characters=strict=0;rows=[];model.eval()
    for batch in loader:
        preds=decode_logits(model(batch[view].cuda()),decode.character)
        for i,(pred,gt) in enumerate(zip(preds,batch['word'])):
            p,g=normalize(pred),normalize(gt);correct+=p==g;strict+=pred==gt
            errors+=Levenshtein.distance(p,g);characters+=len(g)
            rows.append({'sample_id':batch['id'][i],'prediction':pred,'ground_truth':gt,'correct':p==g,'view':view})
    assert len(rows)==len(ds)>0
    if output_predictions:
        Path(output_predictions).parent.mkdir(parents=True,exist_ok=True)
        with Path(output_predictions).open('w') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return {'dataset':'TextZoom/'+partition.removeprefix('test/'),'condition':view,'samples':len(rows),'dataset_samples':len(ds),'partial':False,'accuracy':correct/len(rows),'strict_accuracy':strict/len(rows),'correct':correct,'character_errors':errors,'characters':characters,'cer':errors/max(1,characters)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='weights/tiny/best.pth');p.add_argument('--size',default='tiny',choices=['tiny','base']);p.add_argument('--output',required=True);p.add_argument('--name',default='E0 官方Tiny');p.add_argument('--checkpoint-kind',choices=['best','last','final'],default='best');a=p.parse_args()
    seed_everything(42);checkpoint=ROOT/a.checkpoint;model,cfg,decode=ctc_model(a.size,checkpoint);model=model.cuda().eval()
    out=ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);rows=[]
    for difficulty in ['easy','medium','hard']:
        for view in ['hr','lr']:
            pred=out.parent/(out.stem+f'-{difficulty}-{view}-predictions.jsonl')
            row=evaluate(model,decode,'test/'+difficulty,view,pred);rows.append(row);print(json.dumps(row),flush=True)
    report={'experiment':a.name,'project':'svtrv2-distillation','checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),'checkpoint_kind':a.checkpoint_kind,'input_protocol':'RGB bicubic 32x128 [-1,1]','rows':rows,'size':a.size,'predictions_glob':out.stem+'-*-predictions.jsonl'}
    temp=out.with_suffix('.tmp');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');temp.replace(out)
if __name__=='__main__':main()
