"""Native-image, label-independent geometry for the LR reconstruction branch."""
import math
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from reproduction.textzoom.data import Pairs,image

BASE_SHAPES={1:(64,64),2:(48,96),3:(40,112),4:(32,128)}

def shape_for(width,height,mode='ratio'):
    if mode=='fixed':return (32,128)
    ratio=max(1,min(12,round(width/height)))
    shape=BASE_SHAPES.get(ratio,(32,32*ratio))
    if mode=='safe_ratio':shape=(shape[0],max(96,shape[1]))
    return tuple(x*2 for x in shape) if mode=='ratio2' else shape

def as_tensor(im,shape):
    h,w=shape
    array=np.asarray(im.resize((w,h),Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1
    return torch.from_numpy(array.transpose(2,0,1).copy())

class NativePairs(Dataset):
    def __init__(self,partition,mode='ratio'):
        if partition not in ['train','dev']:raise ValueError('Development branch accepts training/dev only')
        if mode not in ['fixed','ratio','ratio2','safe_ratio']:raise ValueError(mode)
        self.items=Pairs(partition).items;self.mode=mode
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        split,row=self.items[index];lr=image(split,row['index'],'lr');hr=image(split,row['index'],'hr')
        shape=shape_for(*lr.size,self.mode)
        return {'lr':as_tensor(lr,shape),'hr':as_tensor(hr,shape),'word':row['word'],'train_label':row['train_label'],'id':f"{split}/{row['index']:09d}",'shape':shape,'native_size':lr.size}

def grouped_collate(rows):
    groups={}
    for row in rows:groups.setdefault(row['shape'],[]).append(row)
    result=[]
    for shape,items in sorted(groups.items()):
        result.append({'lr':torch.stack([x['lr'] for x in items]),'hr':torch.stack([x['hr'] for x in items]),'word':[x['word'] for x in items],'train_label':[x['train_label'] for x in items],'id':[x['id'] for x in items],'shape':shape,'native_size':[x['native_size'] for x in items]})
    return result

class GeometryBatchSampler:
    """Same128 logical examples/update, all examples once, mostly homogeneous shapes."""
    def __init__(self,items,seed,batch_size=128):
        self.seed=seed;self.batch_size=batch_size;self.buckets={}
        for index,(split,row) in enumerate(items):
            im=image(split,row['index'],'lr');key=shape_for(*im.size,'ratio')
            self.buckets.setdefault(key,[]).append(index)
        self.count=len(items)
    def __len__(self):return math.ceil(self.count/self.batch_size)
    def __iter__(self):
        rng=torch.Generator().manual_seed(self.seed);batches=[];remaining=[]
        for _,indices in sorted(self.buckets.items()):
            order=torch.randperm(len(indices),generator=rng).tolist();ids=[indices[i] for i in order]
            full=len(ids)//self.batch_size*self.batch_size
            batches.extend(ids[i:i+self.batch_size] for i in range(0,full,self.batch_size));remaining.extend(ids[full:])
        order=torch.randperm(len(remaining),generator=rng).tolist();remaining=[remaining[i] for i in order]
        batches.extend(remaining[i:i+self.batch_size] for i in range(0,len(remaining),self.batch_size))
        order=torch.randperm(len(batches),generator=rng).tolist()
        for i in order:yield batches[i]
