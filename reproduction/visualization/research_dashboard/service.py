"""Lightweight read-only OCR comparison dashboard beside native SwanLab."""
import asyncio,csv,io,json,math,re,threading
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from .registry import Registry,BASE
registry=Registry();lock=threading.Lock();HERE=Path(__file__).parent
image_envs={};image_env_lock=threading.Lock()

def refresh():
    with lock:registry.refresh()
@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(refresh)
    async def watch():
        while True:
            await asyncio.sleep(60)
            try:await asyncio.to_thread(refresh)
            except Exception as e:print('SCAN ERROR',type(e).__name__,str(e),flush=True)
    task=asyncio.create_task(watch());yield;task.cancel()
app=FastAPI(title='OCR 科研实验看板',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=HERE/'static'),name='static')
@app.get('/')
def home():return FileResponse(HERE/'static/index.html')
@app.get('/api/catalog')
def catalog():return registry.catalog

def select(project,dataset,condition,protocol,checkpoint_kind='*'):
    if not all([project,dataset,condition,protocol]):raise HTTPException(400,'必须选择同一项目、数据集、条件和输入协议')
    return [r for r in registry.catalog['rows'] if r['project']==project and r['dataset']==dataset and r['condition']==condition and r['protocol']==protocol and (checkpoint_kind=='*' or r['checkpoint_kind']==checkpoint_kind)]
@app.get('/api/compare')
def compare(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*'):
    rows=select(project,dataset,condition,protocol,checkpoint_kind)
    return sorted(rows,key=lambda r:r['accuracy'],reverse=True)
@app.get('/api/charts')
def charts(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*'):
    from .charts import specs
    return specs(select(project,dataset,condition,protocol,checkpoint_kind))
@app.get('/api/curve/{id}')
def curve(id:str):
    try:return registry.curve(id)
    except StopIteration:raise HTTPException(404,'训练记录不存在')
@app.get('/api/export.csv')
def export(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*'):
    rows=select(project,dataset,condition,protocol,checkpoint_kind);out=io.StringIO(newline='')
    fields=['project','model','dataset','condition','checkpoint_kind','protocol','accuracy','cer','samples','parameters','latency_ms','source','checkpoint']
    w=csv.DictWriter(out,fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    return Response('\ufeff'+out.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="ocr-comparison.csv"'})
@app.get('/api/export.json')
def export_json(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*'):
    return Response(json.dumps(select(project,dataset,condition,protocol,checkpoint_kind),ensure_ascii=False,indent=2),media_type='application/json',headers={'Content-Disposition':'attachment; filename="ocr-comparison.json"'})
@app.get('/api/export.svg')
def figure(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*'):
    rows=select(project,dataset,condition,protocol,checkpoint_kind)
    if not rows:raise HTTPException(404,'没有可绘制结果')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,ax=plt.subplots(figsize=(max(7,len(rows)*1.3),4));ax.bar(range(len(rows)),[r['accuracy'] for r in rows],color='#347e89');ax.set_xticks(range(len(rows)));ax.set_xticklabels([r['model']+' ['+r['checkpoint_kind']+']' for r in rows],rotation=25,ha='right',fontproperties=font);ax.set_ylabel('Word accuracy (%)');ax.set_title(dataset+' / '+condition,fontproperties=font);ax.set_ylim(0,100);fig.tight_layout();stream=io.BytesIO();fig.savefig(stream,format='svg');plt.close(fig)
    return Response(stream.getvalue(),media_type='image/svg+xml',headers={'Content-Disposition':'attachment; filename="ocr-comparison.svg"'})
def prediction_paths(row):
    source=Path(row['source']);pattern=row.get('predictions_glob')
    if pattern:return sorted(source.parent.glob(pattern))
    ref=row.get('predictions_file')
    if ref:
        root=Path('/home/gyf')/row['project'];path=Path(str(ref).replace('/workspace',str(root)))
        if not path.is_absolute():path=source.parent/path
        if path.exists() and path.resolve().is_relative_to(root.resolve()):return [path]
    return []
def normalize_prediction(row,text):
    kind=row.get('normalization','raw')
    return re.sub('[^a-zA-Z0-9]','',text).lower() if kind=='lower_alnum' else text.lower() if kind=='lower' else text
def prediction_iter(row):
    for path in prediction_paths(row):
        with path.open() as stream:
            for line_index,line in enumerate(stream,1):
                item=json.loads(line)
                pred=item.get('prediction',item.get('pred'));gt=item.get('ground_truth',item.get('reference',item.get('label')))
                if not isinstance(pred,str) or not isinstance(gt,str):continue
                item=dict(item,prediction=pred,ground_truth=gt,sample_id=str(item.get('sample_id',item.get('id',f'{path.stem}:{line_index}'))),view=item.get('view',row['condition']))
                item['correct']=normalize_prediction(row,pred)==normalize_prediction(row,gt)
                if item.get('view')!=row['condition']:continue
                prefix='test/'+row['dataset'].split('/')[-1]+'/'
                if row['dataset'].startswith('TextZoom/') and '全部' not in row['dataset'] and not item.get('sample_id','').startswith(prefix):continue
                yield item
@app.get('/api/errors')
def errors(id:str,offset:int=0,limit:int=40):
    row=next((r for r in registry.catalog['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    limit=max(1,min(limit,100));offset=max(0,offset);bad=[];total=0
    for item in prediction_iter(row):
        if item.get('correct'):continue
        if offset<=total<offset+limit:bad.append(item)
        total+=1
    return {'total':total,'items':bad,'available':bool(prediction_paths(row))}
@app.get('/api/confusion')
def confusion(id:str):
    from rapidfuzz.distance import Levenshtein
    row=next((r for r in registry.catalog['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    counts={};chars=set()
    for item in prediction_iter(row):
        gt=normalize_prediction(row,item['ground_truth']);pred=normalize_prediction(row,item['prediction'])
        for op in Levenshtein.editops(gt,pred):
            a=gt[op.src_pos] if op.tag!='insert' else '∅';b=pred[op.dest_pos] if op.tag!='delete' else '∅';counts[(a,b)]=counts.get((a,b),0)+1;chars.update([a,b])
    chars=sorted(chars);return {'characters':chars,'data':[[chars.index(a),chars.index(b),n] for (a,b),n in counts.items()],'available':bool(prediction_paths(row))}
@app.get('/api/sample-image')
def generic_image(id:str,sample_id:str):
    row=next((r for r in registry.catalog['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    item=next((x for x in prediction_iter(row) if x['sample_id']==sample_id),None)
    if not item or not isinstance(item.get('image_path'),str):raise HTTPException(404,'没有图像引用')
    root=Path('/home/gyf')/row['project'];path=Path(item['image_path'].replace('/workspace',str(root)))
    if not path.is_absolute():path=root/path
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():raise HTTPException(403,'图像超出当前项目范围')
    from PIL import Image
    stream=io.BytesIO()
    with Image.open(path) as im:im.convert('RGB').save(stream,format='PNG')
    return Response(stream.getvalue(),media_type='image/png')
@app.get('/api/image')
def image(sample_id:str,view:str='lr'):
    if not re.fullmatch(r'test/(easy|medium|hard)/\d{9}',sample_id) or view not in {'hr','lr'}:raise HTTPException(400,'不支持的样本标识')
    import lmdb
    split,index=sample_id.rsplit('/',1);p=Path('/home/gyf/svtrv2-distillation/data/TextZoom')/split
    with image_env_lock:
        if str(p) not in image_envs:image_envs[str(p)]=lmdb.open(str(p),readonly=True,lock=False,readahead=False,max_readers=256)
        env=image_envs[str(p)]
    with env.begin() as txn:data=txn.get(f'image_{view}-{int(index):09d}'.encode())
    if not data:raise HTTPException(404,'图像不存在')
    return Response(data,media_type='image/jpeg' if data.startswith(b'\xff\xd8') else 'image/png')
