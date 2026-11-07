"""Official SVTRv2 training components, with an explicit paired TextZoom adapter."""
import copy,random
import numpy as np
import torch
import yaml
from torchvision import transforms as T
from reproduction.common import ROOT
from reproduction.textzoom.data import Pairs,image
from reproduction.textzoom.geometry.data import GeometryBatchSampler
from openrec.modeling import build_model
from openrec.postprocess import build_post_process
from openrec.preprocess import GTCLabelEncode
from openrec.preprocess.rec_aug import PARSeqAugPIL
from openrec.losses import build_loss
from openrec.optimizer import build_optimizer
from tools.data.ratio_dataset_tvresize import RatioDataSetTVResize

KEYS=['label','label_subs','label_next','length_subs','label_subs_pre','label_next_pre','length_subs_pre','length','ctc_label','ctc_length']

def official_components():
    cfg=yaml.safe_load((ROOT/'weights/tiny/config.yml').read_text())
    post=build_post_process(cfg['PostProcess'],cfg['Global'])
    architecture=copy.deepcopy(cfg['Architecture']);architecture['Decoder']['out_channels']=post.get_character_num()
    model=build_model(architecture)
    checkpoint=torch.load(ROOT/'weights/tiny/best.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint.get('state_dict',checkpoint),strict=True)
    # GTCDecoder uses SGM when training; evaluation returns only the official CTC branch.
    model.decoder.infer_gtc=False
    loss=build_loss(cfg['Loss'])
    return model,loss,post.ctc_label_decode,cfg

def optimizer_for(model,cfg,epochs,batches):
    oc=copy.deepcopy(cfg['Optimizer']);oc['lr']=cfg['Optimizer']['lr']*128/1024
    return build_optimizer(oc,cfg['LRScheduler'],epochs,batches,model)

class OfficialPairs(torch.utils.data.Dataset):
    """Paired adapter; source MSR/augmentation/labels, unchanged train/dev membership.

    Paired data and a fixed logical batch are task adaptations, not an exact
    repeat of the original Union14M pretraining experiment.
    """
    def __init__(self,partition,seed=42,augment=True):
        if partition not in ['train','dev']:raise ValueError('Development only')
        self.items=Pairs(partition).items;self.partition=partition;self.seed=seed;self.epoch=1
        self.augment=PARSeqAugPIL() if partition=='train' and augment else None
        self.encoder=GTCLabelEncode(dict(name='SMTRLabelEncode',sub_str_len=5),25,str(ROOT/'tools/utils/EN_symbol_dict.txt'),False)
        # Reuse the official dataset's resize method, without opening its unrelated LMDBs.
        self.resizer=RatioDataSetTVResize.__new__(RatioDataSetTVResize)
        self.resizer.base_shape=[[64,64],[96,48],[112,40],[128,32]];self.resizer.base_h=32
        self.resizer.padding_rand=False;self.resizer.padding_doub=False;self.resizer.error=0
        self.resizer.interpolation=T.InterpolationMode.BICUBIC;self.resizer.transforms=T.Compose([T.ToTensor(),T.Normalize(.5,.5)])
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        split,row=self.items[index];lr=image(split,row['index'],'lr');hr=image(split,row['index'],'hr')
        ratio=max(1,min(12,round(lr.width/lr.height)));fallback=False
        rs=random.getstate();ns=np.random.get_state()
        seed=(self.seed*1000003+self.epoch*200003+index)%2**32
        random.seed(seed);np.random.seed(seed)
        try:
            if self.augment is not None:
                import imgaug
                imgaug.seed(seed)
                from openrec.preprocess import parseq_aug
                # Cached imgaug operators carry independent RNG state; rebuild per sample.
                parseq_aug._OP_CACHE.clear()
                # Lazy imgaug RNG initialization can consume NumPy randomness on first use.
                random.seed(seed);np.random.seed(seed)
                augmented=self.augment({'image':lr.copy()})['image']
                left=self.resizer.resize_norm_img({'image':augmented},ratio,padding=False)
                # Official loader resamples rejected rotations. Preserve paired coverage instead.
                if left is None:fallback=True;left=self.resizer.resize_norm_img({'image':lr},ratio,padding=False)
            else:left=self.resizer.resize_norm_img({'image':lr},ratio,padding=False)
            right=self.resizer.resize_norm_img({'image':hr},ratio,padding=False)
            assert left is not None and right is not None,'Native pair incompatible with official ratio bucket'
            encoded=self.encoder({'label':row['word']});assert encoded is not None
        finally:random.setstate(rs);np.random.set_state(ns)
        return dict(lr=left['image'],hr=right['image'],labels=[torch.as_tensor(encoded[k]) for k in KEYS],word=row['word'],id=f"{split}/{row['index']:09d}",shape=tuple(left['image'].shape[-2:]),augmentation_fallback=fallback)

def collate(rows):
    grouped={}
    for r in rows:grouped.setdefault(r['shape'],[]).append(r)
    return [dict(lr=torch.stack([r['lr'] for r in items]),hr=torch.stack([r['hr'] for r in items]),labels=[torch.stack([r['labels'][i] for r in items]) for i in range(len(KEYS))],word=[r['word'] for r in items],id=[r['id'] for r in items],augmentation_fallback=sum(r['augmentation_fallback'] for r in items)) for _,items in sorted(grouped.items())]

def flat_grad(loss,parameters,retain_graph=False):
    gradients=torch.autograd.grad(loss,parameters,retain_graph=retain_graph,allow_unused=True)
    return torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1).float() for p,g in zip(parameters,gradients)])
