"""CPU-only saturation screen; does not evaluate a model or assign human labels."""
import argparse,csv,io,json
from collections import Counter,defaultdict
from pathlib import Path
import random
import lmdb
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

BASE=Path('/home/gyf')
TT=BASE/'1-1-2-2-3-mm24/data/raw/totaltext'
SV=BASE/'svtrv2-distillation/data'
SOURCES=('Total-Text','ICDAR2015','TextZoom hard')
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def natural_items():
 d=json.loads((TT/'totaltext_test.json').read_text())
 anns=defaultdict(list)
 for r in d['annotations']:
  if int(r.get('iscrowd',0)) or r.get('transcription','').strip() in ('','###','#','*'):continue
  anns[r['image_id']].append(r)
 for scene in sorted(d['images'],key=lambda x:x['id']):
  with Image.open(TT/scene['file_name']) as f: rgb=f.convert('RGB')
  for a in sorted(anns[scene['id']],key=lambda x:x['id']):
   p=a.get('segmentation',[])
   if not isinstance(p,list):continue
   ps=[list(zip(z[::2],z[1::2])) for z in p if len(z)>=6 and len(z)%2==0]
   if not ps:continue
   xy=sum(ps,[])
   x0=max(0,int(min(x for x,y in xy))); y0=max(0,int(min(y for x,y in xy)))
   x1=min(rgb.width,int(max(x for x,y in xy))+1); y1=min(rgb.height,int(max(y for x,y in xy))+1)
   if x1-x0<2 or y1-y0<2:continue
   m=Image.new('1',(x1-x0,y1-y0)); dr=ImageDraw.Draw(m)
   for z in ps:dr.polygon([(x-x0,y-y0) for x,y in z],fill=1)
   yield dict(id=f'TT:{scene["id"]}:{a["id"]}',source='Total-Text',scene=scene['file_name'],gt=a['transcription'],bbox=[x0,y0,x1,y1]),rgb.crop((x0,y0,x1,y1)),np.asarray(m),rgb
 for name,path,key,prefix,n0 in [('ICDAR2015',SV/'evaluation/IC15_1811','image','IC15',1811),
                              ('TextZoom hard',SV/'TextZoom/test/hard','image_lr','TZH',1343)]:
  with lmdb.open(str(path),readonly=True,lock=False,readahead=False) as db,db.begin() as txn:
   n=int(txn.get(b'num-samples'))
   if n!=n0:raise RuntimeError(f'{name} count changed: {n}')
   for i in range(1,n+1):
    suffix=f'{i:09d}'.encode()
    with Image.open(io.BytesIO(txn.get(key.encode()+b'-'+suffix))) as f: rgb=f.convert('RGB')
    gt=txn.get(b'label-'+suffix).decode('utf-8')
    yield dict(id=f'{prefix}:{i:09d}',source=name,scene=f'{prefix}:{i:09d}',gt=gt),rgb,np.ones((rgb.height,rgb.width),bool),None

def mask(rgb,roi):return (np.asarray(rgb)>=250).all(-1)&roi
def put(canvas,im,xy,sz):
 im=ImageOps.contain(im,sz,Image.Resampling.NEAREST)
 canvas.paste(im,(xy[0]+(sz[0]-im.width)//2,xy[1]+(sz[1]-im.height)//2))

def write_cards(o,drawn):
 rank={r['id']:i for i,r in enumerate(drawn)}; collected={}
 for r,im,roi,scene in natural_items():
  if r['id'] not in rank:continue
  sat=mask(im,roi)
  mag=np.empty_like(np.asarray(im));mag[:]=(255,50,150)
  mixed=(.45*np.asarray(im)+.55*mag).astype(np.uint8)
  overlay=Image.fromarray(np.where(sat[:,:,None],mixed,np.asarray(im)))
  if scene:
   scene=scene.copy();ImageDraw.Draw(scene).rectangle(r['bbox'],outline='red',width=6)
  collected[r['id']]=(im,overlay,scene)
 fnt=ImageFont.truetype(FONT,27); mid=ImageFont.truetype(FONT,18)
 pages=[]
 for lo in range(0,len(drawn),8):
  page=Image.new('RGB',(1440,1580),'#eff3f8'); d=ImageDraw.Draw(page)
  d.text((26,22),f'NATURAL GLARE REVIEW  /  {lo+1:02}-{min(lo+8,len(drawn)):02} OF {len(drawn)}',font=fnt,fill='#172538')
  d.text((27,61),'Left: word crop   |   Middle: saturated pixels in magenta   |   Right: original scene when available',font=mid,fill='#23374b')
  for j,r in enumerate(drawn[lo:lo+8]):
   y=104+j*180
   d.rounded_rectangle((23,y,1417,y+166),radius=12,fill='white',outline='#c3cfe0',width=2)
   d.text((37,y+8),f'{lo+j+1:02}   {r["id"]}   |   {r["source"]}   |   saturated {100*r["saturation"]:.1f}%',font=mid,fill='#172538')
   im,overlay,scene=collected[r['id']]
   put(page,im,(43,y+36),(430,121));put(page,overlay,(498,y+36),(430,121))
   if scene is not None:put(page,scene,(933,y+36),(430,121))
  pages.append(page)
 if pages:pages[0].save(o/'natural-glare-review.pdf',save_all=True,append_images=pages[1:],quality=86,resolution=132)
 if pages:pages[0].resize((1008,1106)).save(o/'review-preview.jpg',quality=86)
def main(out):
 out.mkdir(exist_ok=False,parents=True)
 pool=[]; scanned=Counter(); low=Counter(); counts=Counter()
 for r,im,roi,_ in natural_items():
  scanned[r['source']]+=1
  n=int(roi.sum())
  if not n: continue
  rat=int(mask(im,roi).sum())/n
  if rat>.2:
   pool.append(dict(r,saturation=rat));counts[r['source']]+=1
  if rat<=.05:low[r['source']]+=1
 groups={s:[r for r in pool if r['source']==s] for s in SOURCES}
 rng=random.Random(42)
 for rows in groups.values(): rng.shuffle(rows)
 selected=[];scenes=set()
 while len(selected)<50 and any(groups.values()):
  for s in SOURCES:
   while groups[s]:
    z=groups[s].pop();k=(s,z['scene'])
    if k in scenes:continue
    selected.append(z);scenes.add(k);break
   if len(selected)==50:break
 for file,rows in [('candidates.csv',pool),('review.csv',selected)]:
  with (out/file).open('w',newline='') as f:
   keys=['id','source','scene','saturation']+(['review_label','review_note'] if file=='review.csv' else [])
   w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 write_cards(out,selected)
 print(dict(scanned=scanned,candidates=counts,review=Counter(r['source'] for r in selected),low_saturation_controls=low),flush=True)
 (out/'screening.json').write_text(json.dumps(dict(scanned=scanned,candidates=counts,review=Counter(r['source'] for r in selected),low_saturation_controls=low),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
