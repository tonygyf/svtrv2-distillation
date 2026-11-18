"""Measure the pure replacement with the untouched official weights."""
import sys
from torch.utils.data import DataLoader
from reproduction.common import ROOT, seed_everything
from reproduction.textzoom.aligned.components import OfficialPairs, collate, official_components
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.e3_pilot import save
from reproduction.textzoom.width_mixer.model import WidthMixerRecognizer
from reproduction.textzoom.late_dyt.model import LateDyTRecognizer

if __name__=='__main__':
    branch=sys.argv[1]
    cls,mode={'width_mixer':(WidthMixerRecognizer,'strip'),'late_dyt':(LateDyTRecognizer,'dyt')}[branch]
    seed_everything(42)
    base,_,decoder,_=official_components()
    model=cls(base,mode,42).cuda()
    loader=DataLoader(OfficialPairs('dev',seed=42),batch_size=128,num_workers=4,collate_fn=collate)
    out=ROOT/'reproduction/results/textzoom'/branch.replace('_','-')
    rows=evaluate(model,decoder,loader,out/'cold-dev.jsonl')
    save(out/'cold.json',rows)
    print(rows)
