"""Canonical class-aware target; labels are used only for the training loss."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import hashlib
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F

FONT=Path(importlib.util.find_spec('matplotlib').origin).parent/'mpl-data/fonts/ttf/DejaVuSans.ttf'
FONT_HASH=hashlib.sha256(FONT.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def font():return ImageFont.truetype(str(FONT),24)


@lru_cache(maxsize=40000)
def render(word,characters,width):
    mapping={c:i for i,c in enumerate(characters) if i}
    text=''.join(c for c in word if c in mapping)
    if not text:raise ValueError('No supported glyph characters: '+repr(word))
    f=font();left,top,right,bottom=f.getbbox(text)
    mask=Image.new('L',(max(4,math.ceil(f.getlength(text))+4),max(4,bottom-top+4)),0)
    class_map=np.zeros((mask.height,mask.width),dtype=np.uint8);cursor=2.
    for c in text:
        alpha=Image.new('L',mask.size,0)
        ImageDraw.Draw(alpha).text((cursor,2-top),c,font=f,fill=255)
        class_map[np.asarray(alpha)>=128]=mapping[c]
        cursor+=f.getlength(c)
    mask=Image.fromarray(class_map)
    target=np.asarray(mask.resize((width,32),resample=Image.Resampling.NEAREST),dtype=np.uint8).copy()
    assert (target>0).any() and target.max()<len(characters)
    return target


def glyph_loss(logits,words,characters):
    targets=np.stack([render(word,tuple(characters),logits.shape[-1]) for word in words])
    targets=torch.from_numpy(targets).to(logits.device,dtype=torch.long)
    ce=F.cross_entropy(logits.float(),targets,reduction='none')
    fg=targets>0;bg=~fg
    foreground=(ce*fg).flatten(1).sum(1)/fg.flatten(1).sum(1).clamp_min(1)
    background=(ce*bg).flatten(1).sum(1)/bg.flatten(1).sum(1).clamp_min(1)
    return .5*(foreground+background)
