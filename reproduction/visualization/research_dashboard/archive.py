"""Freeze a project's reports, training curves and predictions without copying weights."""
import hashlib,json,shutil
from datetime import datetime
from pathlib import Path
from .registry import Registry,BASE

PROOFS=BASE/'reports/research-dashboard/proof'

def snapshot(project='svtrv2-distillation'):
    registry=Registry();catalog=registry.refresh()
    stamp=datetime.now().astimezone();identifier=project+'-'+stamp.strftime('%Y%m%d-%H%M%S')
    dest=PROOFS/identifier;dest.mkdir(parents=True,exist_ok=False)
    catalog=dict(catalog,rows=[r for r in catalog['rows'] if r['project']==project],curves=[c for c in catalog['curves'] if c['project']==project],warnings=[w for w in catalog['warnings'] if w['project']==project])
    copied={}
    def keep(source):
        source=Path(source)
        if source in copied:return copied[source]
        target=dest/'sources'/hashlib.sha256(str(source.parent).encode()).hexdigest()[:16]/source.name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);copied[source]=target
        return target
    for row in catalog['rows']:
        source=Path(row['source']);row['source_original']=str(source);row['source']=str(keep(source))
        if row.get('predictions_glob'):
            for p in source.parent.glob(row['predictions_glob']):keep(p)
        elif row.get('predictions_file'):
            p=Path(str(row['predictions_file']).replace('/workspace','/home/gyf/'+project))
            if not p.is_absolute():p=source.parent/p
            root=Path('/home/gyf')/project
            if p.is_file() and p.resolve().is_relative_to(root.resolve()):row['predictions_file']=str(keep(p))
    for curve in catalog['curves']:
        curve['source_original']=curve['source'];curve['source']=str(keep(curve['source']))
    catalog['proof']={'id':identifier,'created_at':stamp.isoformat(),'project':project,'frozen':True}
    (dest/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
    for name in ['index.html','native_bridge.js','echarts.min.js']:
        p=Path(__file__).parent/'static'/name
        if p.exists():target=dest/'ui'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(p,target)
    files=[]
    for path in sorted(dest.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            files.append({'path':str(path.relative_to(dest)),'bytes':path.stat().st_size,'sha256':digest})
    manifest={'id':identifier,'created_at':stamp.isoformat(),'project':project,'rows':len(catalog['rows']),'curves':len(catalog['curves']),'files':files,'checkpoint_policy':'Original checkpoints retained in place; report checkpoint hashes preserved. No weights deleted or duplicated.'}
    (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'id':identifier,'folder':str(dest),'rows':manifest['rows'],'files':len(files)},ensure_ascii=False))
    return manifest
if __name__=='__main__':snapshot()
