"""Post-training fixedLast ESTR60 reporting; scores already exposed, no selection."""
import json
from PIL import Image
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.estr import evaluate as estr
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.kdltr.run import OUT,RUN,CODE,SEEDS


def main():
    original=read(estr.OUT/'protocol.json')
    records={r['sample_id']:r for r in original['images']}
    resizer=OfficialPairs('dev',augment=False).resizer;groups={}
    for row in records.values():
        assert sha(ROOT/row['image_path'])==row['sha256']
        with Image.open(ROOT/row['image_path']) as im:
            im=im.convert('RGB');ratio=max(1,min(12,round(im.width/im.height)))
            value=resizer.resize_norm_img({'image':im},ratio,padding=False)['image']
        groups.setdefault(tuple(value.shape),[]).append((row['sample_id'],value))
    estr.OUT=OUT/'estr';estr.OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for seed in SEEDS:
        path=RUN/f'{CODE}-seed{seed}/last.pth'
        item=dict(code=CODE,seed=seed,size='tiny',kind='last',checkpoint=str(path.relative_to(ROOT)),checkpoint_sha256=sha(path))
        results.append(estr.evaluate_one(item,groups,records))
    summary=estr.summarize(results,dict(comparisons=[],limits=['已暴露ESTR60，报告性补测，不用于调参或选择检查点。']))
    save(estr.OUT/'completed.json',dict(status='complete',evaluations=3,selection_allowed=False))

if __name__=='__main__':main()
