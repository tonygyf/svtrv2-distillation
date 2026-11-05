"""Read-only adapters for OCR reports and curves; no cross-dataset ranking."""
import hashlib,json,math,os,time
from pathlib import Path
import sys
BASE=Path('/home/gyf/experiment_hub');sys.path.insert(0,str(BASE))
from hub_common import records,projects
LABELS={'none':'A 无蒸馏基线','kd':'B 标准 KD','rld':'C RLD','skd':'D SKD','rld_skd':'E RLD+SKD'}
SKIP={'data','datasets','weights','references','venv','.git','__pycache__','smoke','bs256-preflight','batch1024-check','full-batch-check','smoke-filter-check','runtime','upstream','ports','source_snapshots','backups','diagnostics','proof'}
REPORT_ROOTS=['reproduction/results','results','outputs','reports']
def files(root):
    for folder in REPORT_ROOTS+['reproduction/runs','runs','work']:
        start=root/folder
        if not start.exists():continue
        for base,dirs,names in os.walk(start):
            dirs[:]=[d for d in dirs if d not in SKIP and not d.startswith('.') and 'smoke' not in d]
            for name in names:
                p=Path(base)/name
                if p.is_symlink() or not p.is_file():continue
                if name.endswith('.json') and not any(s in name.lower() for s in ['manifest','audit','config','completed','summary','inventory','predictions']):yield p
                elif name in {'events.jsonl','train_events.jsonl','metrics.jsonl','train.log'}:yield p

def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def model_label(path,data):
    if data.get('experiment'):return data['experiment']
    for method,label in LABELS.items():
        if path.stem=='full-'+method:return label
    if '-official-' in path.name:return '官方 '+path.name.split('-')[0].title()+' 参考'
    return data.get('model',data.get('name',path.stem))
def parse_report(path,root):
    data=json.loads(path.read_text());raw=data.get('rows') if isinstance(data,dict) else None
    if isinstance(data,dict) and isinstance(data.get('dataset'),dict) and isinstance(data.get('result'),dict):
        result=data['result'];metric=result.get('lower_alnum',{})
        if result.get('complete') and finite(metric.get('word_accuracy')):
            ds=data['dataset'];name=ds.get('name') or ('LSTR/test' if 'lstr' in data.get('format','') else Path(ds.get('path','unknown')).name)
            raw=[{'dataset':name,'condition':'clean','accuracy':metric['word_accuracy'],'cer':metric.get('cer'),'samples':metric.get('samples'),'correct':metric.get('correct_words'),'character_errors':metric.get('edit_operations'),'characters':metric.get('reference_characters')}]
            data=dict(data,experiment=data.get('baseline',path.parent.name),checkpoint_kind='final',normalization='lower_alnum',predictions_file=result.get('records'),input_protocol=str(ds.get('input_hw'))+' lower_alnum; data='+ds.get('sha256','unknown'))
    if not isinstance(raw,list):
        if isinstance(data,dict) and ('accuracy' in data or 'cer' in data) and data.get('dataset'):raw=[data]
        else:return []
    label=model_label(path,data);protocol=data.get('input_protocol','official MSR test resize')
    normalization=data.get('normalization','lower_alnum' if root.name=='svtrv2-distillation' else 'raw')
    protocol=protocol+'; norm='+normalization
    checkpoint=data.get('checkpoint','');kind=data.get('checkpoint_kind') or ('best' if '-official-' in path.name else 'last' if path.name.startswith('full-') else 'unknown')
    training={}
    cp=Path(checkpoint.replace('/workspace',str(root))) if checkpoint else None
    if cp and (cp.parent/'config.json').exists():
        try:training=json.loads((cp.parent/'config.json').read_text())
        except ValueError:pass
    signature=hashlib.sha1(str(path).encode()).hexdigest()[:12];rows=[]
    efficiency=data.get('efficiency',{});measure=efficiency.get('measurements',[{}]);measure=measure[0] if measure else {}
    for index,r in enumerate(raw):
        if not isinstance(r,dict) or not finite(r.get('accuracy')) or not r.get('dataset'):continue
        if r.get('partial') or (r.get('dataset_samples') and r.get('samples')!=r.get('dataset_samples')):continue
        accuracy=float(r['accuracy']);cer=r.get('cer')
        if not 0<=accuracy<=1:raise ValueError('accuracy must be a fraction in [0,1]')
        rows.append({'id':f'{signature}-{index}','project':root.name,'model':label,'dataset':r['dataset'],'condition':r.get('condition','clean'),'checkpoint_kind':kind,'protocol':protocol,'accuracy':accuracy*100,'cer':cer*100 if finite(cer) else None,'samples':r.get('samples'),'correct':r.get('correct'),'character_errors':r.get('character_errors'),'characters':r.get('characters'),'parameters':efficiency.get('parameters'),'latency_ms':measure.get('batch_ms'),'source':str(path),'checkpoint':checkpoint,'predictions_glob':data.get('predictions_glob'),'predictions_file':data.get('predictions_file'),'normalization':normalization,'mtime':path.stat().st_mtime,'training':training,'seed':data.get('seed',training.get('seed')),'research_family':data.get('research_family',data.get('experiment_family'))})
    for condition in {r['condition'] for r in rows}:
        for name,prefix,count in [('Common（6集均值）','evaluation/',6),('Union14M（7集均值）','u14m/',7),('OST（2集均值）','OST/',2),('TextZoom/全部（按图加权）','TextZoom/',3)]:
            group=[r for r in rows if r['condition']==condition and r['dataset'].startswith(prefix)]
            if len(group)!=count:continue
            total=sum(r['samples'] or 0 for r in group);correct=sum(r['correct'] or 0 for r in group)
            item=dict(group[0],id=f'{signature}-{name}-{condition}',dataset=name,samples=total,correct=correct,accuracy=correct/total*100 if name.startswith('TextZoom') else sum(r['accuracy'] for r in group)/count)
            chars=sum(r['characters'] or 0 for r in group);errors=sum(r['character_errors'] or 0 for r in group)
            item.update(characters=chars,character_errors=errors,cer=errors/chars*100 if chars else None);rows.append(item)
    return rows
class Registry:
    def __init__(self):self.cache={};self.catalog={'rows':[],'curves':[],'warnings':[]};self.version=0
    def refresh(self):
        allrows=[];curves={};warnings=[];roots=list(projects())
        for root in roots:
            for path in files(root):
                if path.stat().st_size>50_000_000:continue
                if path.suffix=='.json' and not path.name.endswith('.log.json'):
                    stamp=(path.stat().st_mtime_ns,path.stat().st_size)
                    try:
                        if path not in self.cache or self.cache[path][0]!=stamp:self.cache[path]=(stamp,parse_report(path,root))
                        allrows+=self.cache[path][1]
                    except (ValueError,KeyError,TypeError) as e:warnings.append({'project':root.name,'source':str(path),'error':str(e)})
                else:
                    if path.name.endswith('.log.json'):
                        with path.open() as stream:
                            if not any('"mode"' in line for line in stream):continue
                    key=str(path.parent)
                    if path.name=='train.log' and any((path.parent/n).exists() for n in ['events.jsonl','train_events.jsonl','metrics.jsonl']):continue
                    name=str(path.parent.relative_to(root));config=path.parent/'config.json'
                    if config.exists():
                        try:name=json.loads(config.read_text()).get('name',name)
                        except ValueError:pass
                    if '/full/' in str(path):
                        method=path.parent.parent.name;stage=path.parent.name;name=LABELS.get(method,method)+' | '+stage.replace('stage','第')+'阶段训练'
                    curves[key]={'id':hashlib.sha1(str(path).encode()).hexdigest()[:12],'project':root.name,'name':name,'source':str(path),'points_kind':'process'}
        unique={}
        for r in sorted(allrows,key=lambda r:r['mtime']):
            k=tuple(r[x] for x in ['project','model','dataset','condition','checkpoint_kind','protocol']);unique[k]=r
        self.catalog={'generated_at':time.strftime('%Y-%m-%d %H:%M:%S'),'rows':list(unique.values()),'curves':sorted(curves.values(),key=lambda x:Path(x['source']).stat().st_mtime,reverse=True),'warnings':warnings,'schema':'ocr-dashboard-v1','native_dashboard':'http://100.88.81.10:5094','metrics':{'accuracy':{'label':'词准确率','unit':'%','direction':'max','kind':'final'},'cer':{'label':'字符错误率 CER','unit':'%','direction':'min','kind':'final'},'latency_ms':{'label':'推理延迟','unit':'ms','direction':'min','kind':'final'}}}
        self.version+=1
        dest=BASE/'reports/research-dashboard';dest.mkdir(parents=True,exist_ok=True);temp=dest/'catalog.tmp';temp.write_text(json.dumps(self.catalog,ensure_ascii=False)+'\n');temp.replace(dest/'catalog.json')
        return self.catalog
    def curve(self,id):
        item=next(x for x in self.catalog['curves'] if x['id']==id);merged={}
        source=Path(item['source']);x_label='源 step'
        if source.name.endswith('.log.json'):
            observations=[]
            with source.open() as stream:
                for line in stream:
                    row=json.loads(line)
                    if row.get('mode') not in {'train','val'}:continue
                    step=row.get('global_step',row.get('iter'))
                    if finite(step):observations.append((int(step),row))
            resets=any(b[0]<a[0] for a,b in zip(observations,observations[1:]))
            x_label='日志观测序号（源 iter 会重置）' if resets else '源 iter'
            for index,(step,row) in enumerate(observations,1):
                values={row['mode']+'/'+k:v for k,v in row.items() if finite(v) and k not in {'iter','global_step'}}
                values['progress/source_iter']=step
                merged.setdefault(index if resets else step,{}).update(values)
        else:
            for step,values in records(source):merged.setdefault(step,{}).update(values)
        tags={tag for value in merged.values() for tag in value if tag not in {'progress/source_step','metrics/fps','metrics/num_samples'}}
        aliases={'loss':'训练/总损失','ctc_loss':'训练/CTC 损失','gtc_loss':'训练/SGM 损失','kd_loss':'蒸馏/KD 损失','distill_kd':'蒸馏/KD 损失','distill_rld':'蒸馏/RLD 损失','distill_skd':'蒸馏/SKD 损失','lr':'训练/学习率','grad_norm':'训练/梯度范数','epoch':'进度/轮次','accuracy':'验证/词准确率（比例）','acc':'验证/词准确率（比例）'}
        series={};sources={}
        for tag in tags:
            canonical=aliases.get(tag.rsplit('/',1)[-1],tag)
            if canonical in series:canonical=tag
            series[canonical]=[[step,value[tag]] for step,value in sorted(merged.items()) if tag in value];sources[canonical]=tag
        return {'name':item['name'],'series':series,'source_metric_names':sources,'x_label':x_label}
