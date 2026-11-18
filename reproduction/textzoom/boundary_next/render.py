"""Render train transcripts with known occurrence centers, including overlapping glyphs."""
import hashlib
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from reproduction.common import ROOT
FONT=ROOT/'reproduction/results/textzoom/boundary-next/fonts/DejaVuSans.ttf'


def render(words,ids,shape,seed,epoch):
    h,w=shape;images=[];targets=[];font=ImageFont.truetype(str(FONT),40)
    for text,key in zip(words,ids):
        digest=hashlib.sha256(f'{seed}/{epoch}/{key}'.encode()).digest();rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
        spacing=float(rng.uniform(.85,1.05));positions=[];cursor=8.
        for char in text:
            advance=max(float(font.getlength(char)),1.);positions.append((cursor,advance));cursor+=advance*spacing
        width=max(16,int(cursor+10));canvas=Image.new('RGB',(width,64),'white');draw=ImageDraw.Draw(canvas)
        for char,(x,advance) in zip(text,positions):draw.text((x,5),char,font=font,fill=(15,15,15))
        centers=[x+advance/2 for x,advance in positions]
        boundaries=[(a+b)/2/width for a,b in zip(centers,centers[1:])]
        image=canvas.resize((w,h),Image.Resampling.BICUBIC)
        image=image.resize((max(4,w//2),max(4,h//2)),Image.Resampling.BICUBIC).resize((w,h),Image.Resampling.BICUBIC)
        image=image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0,.6))))
        array=np.asarray(image,dtype=np.float32)/127.5-1
        images.append(torch.from_numpy(array).permute(2,0,1).contiguous())
        # Soft boundaries distinguish occurrences, not blank pixels or class masks.
        t=w//4;axis=(np.arange(t)+.5)/t;target=np.zeros(t,dtype=np.float32)
        for boundary in boundaries:target=np.maximum(target,np.exp(-.5*((axis-boundary)*t/.65)**2).astype(np.float32))
        targets.append(torch.from_numpy(target))
    return torch.stack(images),torch.stack(targets)
