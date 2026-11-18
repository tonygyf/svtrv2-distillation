"""Record the immediate, untuned replacement effect on Dev837."""
from torch.utils.data import DataLoader
from reproduction.common import ROOT, seed_everything
from reproduction.textzoom.aligned.components import OfficialPairs, collate, official_components
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.e3_pilot import save
from reproduction.textzoom.warm_mixing.model import WarmMixRecognizer
from reproduction.textzoom.warm_norm.model import WarmNormRecognizer

OUT=ROOT/'reproduction/results/textzoom/parts-next/cold'
MODELS=(('original',None,None),('convglu',WarmMixRecognizer,'convglu'),
        ('inception',WarmMixRecognizer,'inception'),('dyt',WarmNormRecognizer,'dyt'))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    data=DataLoader(OfficialPairs('dev',seed=42),batch_size=128,num_workers=4,collate_fn=collate)
    rows={}
    for label,cls,mode in MODELS:
        seed_everything(42)
        base,_,decoder,_=official_components()
        model=cls(base,mode,42) if cls else base
        rows[label]=evaluate(model.cuda(),decoder,data,OUT/f'{label}-dev.jsonl')
        save(OUT/'scores.json',rows)
        print(label,rows[label],flush=True)
        del model,base
