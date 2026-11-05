"""CPU-only exact overlap audit against all locally available filtered pretraining images."""
import hashlib,io,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import lmdb
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/textzoom/e3'

def signatures(raw):
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    pixels=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    x=im.resize((128,32),Image.Resampling.BICUBIC)
    canonical=hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()
    return hashlib.sha256(raw).hexdigest(),pixels,canonical

def scan(args):
    path,target=args;start=time.monotonic();env=lmdb.open(str(path),readonly=True,lock=False,readahead=False)
    n=0;invalid=[];matches=[];totals={k:0 for k in ['encoded','decoded_rgb','network_input_rgb']}
    with env.begin() as tx:
        expected=int(tx.get(b'num-samples'));cursor=tx.cursor()
        if not cursor.set_range(b'image-'):raise RuntimeError('No image keys')
        while cursor.key().startswith(b'image-'):
            key=cursor.key().decode();raw=cursor.value();n+=1
            try:
                for kind,digest in zip(totals,signatures(raw)):
                    if digest in target[kind]:
                        totals[kind]+=1
                        if len(matches)<100:matches.append({'kind':kind,'pretraining_key':key,'textzoom':target[kind][digest][:4]})
            except (OSError,ValueError) as e:
                if len(invalid)<100:invalid.append({'key':key,'error':str(e)})
            if n%100000==0:print(path.name,n,'/',expected,flush=True)
            if not cursor.next():break
    env.close();assert n==expected,(path,n,expected)
    result={'subset':path.name,'images':n,'expected':expected,'seconds':time.monotonic()-start,'invalid_image_examples':invalid,'matches':totals,'examples':matches}
    (OUT/(path.name+'-overlap-audit.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);target={k:{} for k in ['encoded','decoded_rgb','network_input_rgb']};images=0
    for split in ['train1','train2','test/easy','test/medium','test/hard']:
        env=lmdb.open(str(ROOT/'data/TextZoom'/split),readonly=True,lock=False,readahead=False)
        with env.begin() as tx:
            for index in range(1,int(tx.get(b'num-samples'))+1):
                for view in ['hr','lr']:
                    raw=tx.get(f'image_{view}-{index:09d}'.encode());name=f'{split}/{index:09d}/{view}'
                    for kind,digest in zip(target,signatures(raw)):target[kind].setdefault(digest,[]).append(name)
                    images+=1
        env.close()
    paths=sorted((ROOT/'data/Union14M-L-LMDB-Filtered').iterdir());paths=[p for p in paths if (p/'data.mdb').exists()]
    assert len(paths)==5
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(scan,[(p,target) for p in paths]))
    result={'status':'complete','target_textzoom_images':images,'pretraining_images':sum(r['images'] for r in results),'methods':['SHA256 encoded bytes','SHA256 decoded RGB + dimensions','SHA256 bicubic RGB 128x32 network input'],'subsets':results,'matches':{k:sum(r['matches'][k] for r in results) for k in target},'limits':['Local filtered training snapshot is checked, not every possible upstream training stage.','No scene-ID, semantic or lossy-reencoding near-duplicate independence claim.','Does not replace scene-disjoint independent external testing.'],'data_manifest_sha256':hashlib.sha256((ROOT/'reproduction/results/data-manifest.json').read_bytes()).hexdigest()}
    (OUT/'pretraining-overlap-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='subsets'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
