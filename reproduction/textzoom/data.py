"""Paired TextZoom LMDB access, deterministic train/dev split and audit."""
import hashlib,io,json,re
from pathlib import Path
import lmdb
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from reproduction.common import ROOT

DATA=ROOT/'data/TextZoom'
OUT=ROOT/'reproduction/results/textzoom'
_ENVS={}
def env(split):
    if split not in _ENVS:
        _ENVS[split]=lmdb.open(str(DATA/split),readonly=True,lock=False,readahead=False,max_readers=256)
    return _ENVS[split]
def normalize(text):return re.sub('[^a-zA-Z0-9]','',text).lower()
def image(split,index,view):
    with env(split).begin() as txn:raw=txn.get(f'image_{view}-{index:09d}'.encode())
    if raw is None:raise ValueError((split,index,view))
    return Image.open(io.BytesIO(raw)).convert('RGB')
def tensor(im):
    # One declared 32x128 bicubic input protocol for every HR/LR comparison.
    x=np.asarray(im.resize((128,32),Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1
    return torch.from_numpy(x.transpose(2,0,1).copy())
def audit():
    from reproduction.common import ctc_model
    _,_,decode=ctc_model('tiny')
    chars=set(decode.character[1:]);splits={};test_hashes=set();sizes={}
    for split in ['test/easy','test/medium','test/hard','train1','train2']:
        entries=[];shape={}
        with env(split).begin() as txn:
            n=int(txn.get(b'num-samples'))
            for i in range(1,n+1):
                word=txn.get(f'label-{i:09d}'.encode()).decode('utf-8')
                hashes=[]
                for v in ['hr','lr']:
                    raw=txn.get(f'image_{v}-{i:09d}'.encode());im=Image.open(io.BytesIO(raw));im.load()
                    k=f'{v}:{im.width}x{im.height}';shape[k]=shape.get(k,0)+1
                    hashes.append(hashlib.sha256(raw).hexdigest())
                if split.startswith('test'):test_hashes.update(hashes)
                label=''.join(c for c in word if c in chars)
                entries.append({'index':i,'word':word,'train_label':label,'pair_hashes':hashes})
        splits[split]=entries;sizes[split]={'samples':n,'shapes':shape}
    excluded={'test_overlap':0,'invalid_training_label':0};counts={'train':0,'dev':0}
    for split in ['train1','train2']:
        for r in splits[split]:
            if any(h in test_hashes for h in r['pair_hashes']):r['partition']='excluded';excluded['test_overlap']+=1
            elif not 0<len(r['train_label'])<=25:r['partition']='excluded';excluded['invalid_training_label']+=1
            else:
                r['partition']='dev' if int(r['pair_hashes'][0][:8],16)%20==0 else 'train';counts[r['partition']]+=1
    result={'source':'official TextZoom Google Drive LMDBs','splits':splits,'sizes':sizes,'training_partition_counts':counts,'excluded':excluded,'input_protocol':'RGB, bicubic 32x128, [-1,1]','evaluation':'all test pairs, ASCII alphanumeric lowercase word accuracy and pooled CER; strict accuracy also recorded'}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'data-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'sizes':sizes,'counts':counts,'excluded':excluded}),flush=True)
    return result
class Pairs(Dataset):
    def __init__(self,partition):
        if partition.startswith('test/') and not (OUT/'data-audit.json').exists():
            with env(partition).begin() as txn:
                self.items=[(partition,{'index':i,'word':txn.get(f'label-{i:09d}'.encode()).decode(),'train_label':''}) for i in range(1,int(txn.get(b'num-samples'))+1)]
            return
        meta=json.loads((OUT/'data-audit.json').read_text());self.items=[]
        for split,items in meta['splits'].items():
            for row in items:
                if partition==split or (split.startswith('train') and row['partition']==partition):self.items.append((split,row))
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        split,row=self.items[index]
        return {'hr':tensor(image(split,row['index'],'hr')),'lr':tensor(image(split,row['index'],'lr')),'word':row['word'],'train_label':row['train_label'],'id':f"{split}/{row['index']:09d}"}
if __name__=='__main__':audit()
