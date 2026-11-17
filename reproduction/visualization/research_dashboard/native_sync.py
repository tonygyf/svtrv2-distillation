"""Register completed TextZoom training histories in native SwanLab, CPU/local only."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
import swanlab
ROOT=Path('/home/gyf/svtrv2-distillation')
HUB=Path('/home/gyf/experiment_hub')
CURRENT_ONLY=os.environ.get('SWAN_SYNC_CURRENT')=='1'
DEST=HUB/('swanlog/svtrv2-alignment' if CURRENT_ONLY else 'swanlog/svtrv2-distillation')
STATE=HUB/('reports/native-alignment-sync.json' if CURRENT_ONLY else 'reports/native-textzoom-sync.json')
LABELS={'APCRD-E1':'归因对照·LR监督','APCRD-E3B':'归因对照·原E3-B','APCRD-Schedule':'仅渐进调度','APCRD-Cap':'渐进调度+范数限制','APCRD-Full':'渐进调度+范数限制+投影','APCRD-v1':'渐进自适应·CTC梯度优先','APCRD-Progressive':'全程LR·渐进KD','Transfer-Supervised':'统一入口·LR监督','Transfer-E3B':'统一入口·原E3-B','E6-Stagewise':'固定HR教师·E3-B阶段课程','C-Sup':'质量课程·无KD','C-FixedKD':'质量课程·固定HR教师','C-RelayKD':'阶段教师接力KD','CCSD-v1':'混淆序列间隔KD','AGRD-v1':'识别敏感残差KD','E1':'LR监督微调','E2':'HR→LR普通KD','E2T':'微调HR教师KD','T':'HR教师微调','E3-A':'教师正确性门控','E3-B':'教师置信度KD','DLRG-v1':'字符对齐KD原型','TAG-v1':'教师优势门控','E5-FD':'末层特征KD','E1-SW':'逐步冻结·无KD','E1-C':'像素课程·无KD'}
LABELS.update({'GR-Fixed':'新入口·固定尺寸对照','GR-Geometry':'比例输入·无KD','GR-K':'比例输入+KD','GR-A':'比例输入+合成增强','GR-AK':'比例输入+增强+KD','GR-R':'比例输入+恢复','GR-RK':'比例输入+恢复+KD','GR-RA':'比例输入+恢复+增强','GR-RAK':'比例输入+恢复+增强+KD'})
LABELS.update({'Aligned-E1': '官方组件对齐·监督基线', 'Aligned-E3B': '官方组件对齐·置信度KD·Tiny教师', 'Aligned-E3B-BaseT': '官方组件对齐·置信度KD·Base教师', 'Aligned-Cap': '官方组件对齐·调度+范数限制·Tiny教师', 'Aligned-Cap-BaseT': '官方组件对齐·调度+范数限制·Base教师', 'Aligned-Full': '官方组件对齐·调度+范数限制+投影·Tiny教师'})
LABELS.update({'Aligned-Student-Proj':'官方组件对齐·学生自适应+投影·Tiny教师','Aligned-Student-BaseT-Proj':'官方组件对齐·学生自适应+投影·Base教师','Aligned-Student':'官方组件对齐·学生状态自适应·Tiny教师','Aligned-Student-BaseT':'官方组件对齐·学生状态自适应·Base教师'})
LABELS.update({'Domain-A':'官方底座·退化增强','Domain-AK':'官方底座·增强+KD','Domain-L':'官方底座·双LR算力对照','Domain-H':'官方底座·共享HR辅助分支','Domain-LK':'官方底座·双LR+KD','Domain-HK':'官方底座·HR辅助+KD','Domain-ALK':'官方底座·增强+双LR+KD','Domain-AHK':'官方底座·增强+HR辅助+KD','Domain-AH':'官方底座·增强+HR辅助','Domain-AL':'官方底座·增强+双LR'})
LABELS.update({'StageAux-S1':'全程LR·HR→MR→LR辅助课程','StageAux-S2':'全程LR·三阶段辅助课程+固定HR教师KD'})
LABELS.update({'Order-Reverse':'S1机制·反向LR→MR→HR','Order-MR':'S1机制·固定MR辅助','Order-Mixed':'S1机制·逐图等曝光随机混合'})
LABELS.update({'End-HLM':'终点机制·HR→LR→MR','End-MLH':'终点机制·MR→LR→HR','End-HMH':'终点机制·HR→MR→HR'})
LABELS.update({'AQ-Rank':'质量辅助探索·训练难度自适应','AQ-Shuffle':'质量辅助探索·等曝光打乱对照'})
LABELS.update({'KD-Reverse-Base':'反向课程+Base教师置信度KD','KD-Reverse-Tiny':'反向课程+Tiny教师置信度KD','KD-HMH-Base':'HMH+Base教师置信度KD','KD-S1-Base':'S1+Base教师置信度KD'})
LABELS['Norm-Reverse-Base']='归一化干预·原始序列NLL×训练集固定尺度'
LABELS['Moment-Reverse-Base']='原序列KD+CTC期望输出长度迁移'
LABELS['Select-Reverse-Base']='条件式迁移·逐转写编辑改善筛选'
LABELS['KDLTR-CTC-Adapt-Reverse-Base']='反向课程·KD-LTR的CTC适配·Base教师'
LABELS.update({'DPDefault-E1':'DropPath对照·单LR·默认','DPDefault-DualLR':'DropPath对照·双LR·默认',
    'DPZero-E1':'DropPath对照·单LR·关闭','DPZero-DualLR':'DropPath对照·双LR·关闭',
    'Consistency-DualLR':'双LR·同图一致性自蒸馏'})
SETTINGS=swanlab.Settings(interactive=False,probe={k:False for k in ['hardware','runtime','requirements','git','monitor','swanlab']},terminal={'proxy_type':'none'})

def identify(folder,cfg):
    if cfg.get('method') in LABELS:return cfg['method']
    name=folder.name
    for code in ['E6-Stagewise','C-Sup','C-FixedKD','C-RelayKD','CCSD-v1','AGRD-v1','E1-SW','E1-C','E5-FD','DLRG-v1','TAG-v1','E3-A','E3-B']:
        if name.startswith(code):return code
    if name=='T-hrft':return 'T'
    if name=='E2-adaptedKD':return 'E2T'
    if name.startswith('E1'):return 'E1'
    if name.startswith('E2'):return 'E2'
    raise ValueError('Unclassified formal TextZoom run: '+str(folder))

def discover():
    items=[]
    for parent in (ROOT/'reproduction/runs').glob('textzoom*'):
        for donepath in parent.rglob('completed.json'):
            folder=donepath.parent
            if 'diagnostics' in folder.parts:continue
            done=json.loads(donepath.read_text())
            if done.get('smoke') or done.get('global_step',0)<=0:continue
            files=[folder/n for n in ['config.json','events.jsonl','completed.json']]
            if not all(p.is_file() for p in files):continue
            cfg=json.loads(files[0].read_text());code=identify(folder,cfg)
            if CURRENT_ONLY and not code.startswith(('Aligned-','Domain-','StageAux-','Order-','End-','AQ-','KD-','KDLTR-','Norm-','Moment-','Select-','DPDefault-','DPZero-','Consistency-')):continue
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            relative=str(folder.relative_to(ROOT));signature=hashlib.sha256((relative+json.dumps(hashes,sort_keys=True)).encode()).hexdigest()
            items.append({'folder':folder,'code':code,'seed':cfg['seed'],'config':cfg,'completion':done,'source_sha256':hashes,'signature':signature,'run_id':signature[:8],'name':f'{code} s{cfg["seed"]} | {LABELS[code]} · TextZoom'})
    return sorted(items,key=lambda r:(r['folder']/'completed.json').stat().st_mtime)

def save(state):
    STATE.parent.mkdir(parents=True,exist_ok=True);tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');tmp.replace(STATE)

def import_one(item):
    records=[json.loads(x) for x in (item['folder']/'events.jsonl').read_text().splitlines()]
    validation=[r for r in records if r['event']=='validation'];assert validation
    rows={}
    for r in records:
        if r['event']=='train':
            values={'TextZoom/训练/'+k:float(v) for k,v in r.items() if k not in ['event','step','epoch'] and isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)}
        elif r['event']=='validation':
            m=r['metrics'];values={'TextZoom/开发/词准确率_percent':100*m['accuracy']}
            if 'cer' in m:values['TextZoom/开发/CER_percent']=100*m['cer']
        elif r['event']=='transfer_epoch':
            values={'TextZoom/每轮迁移/'+k:float(v) for k,v in r.items() if k not in ['event','epoch','step'] and isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)}
            for label,value in zip(['min','p10','median','p90','max'],r.get('teacher_weight_quantiles',[])):
                values['TextZoom/教师权重/'+label]=value
        elif r['event']=='gradient_diagnostic':
            values={'TextZoom/归一化梯度/'+k:float(v) for k,v in r.items() if k not in ['event','epoch','step'] and isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)}
        else:continue
        rows.setdefault(r['step'],{}).update(values)
    run=swanlab.init(project='svtrv2-distillation',name=item['name'],group='TextZoom/'+item['code'],tags=['TextZoom','正式训练',item['code']],id=item['run_id'],mode='local',log_dir=str(DEST),settings=SETTINGS,
        description='已完成训练日志的本地回填；不重新训练。完成状态指训练及导入完成，不代表方法有效。',
        config={'source_file':str(item['folder']/'events.jsonl'),'source_project':'svtrv2-distillation','scope':'completed recorded training, local CPU import; no new training or test inference','method':item['code'],'seed':item['seed'],'original_config':item['config'],'completion':item['completion'],'latest_validation':validation[-1]['metrics'],'best_validation_epoch':max(validation,key=lambda r:r['metrics']['accuracy'])['epoch'],'final_metric_policy':'Final Best/Last comparisons live in the research overview; do not log one-point final numeric lines.','source_sha256':item['source_sha256']})
    try:
        for step,values in sorted(rows.items()):run.log(values,step=step)
        run.finish()
    except Exception:
        run.finish(state='crashed');raise
    return {'name':item['name'],'code':item['code'],'seed':item['seed'],'run_id':item['run_id'],'folder':str(item['folder']),'source_sha256':item['source_sha256'],'history_points':len(rows),'last_step':max(rows),'imported_at':time.time()}

def main():
    STATE.parent.mkdir(parents=True,exist_ok=True)
    with STATE.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(STATE.read_text()) if STATE.exists() else {'sources':{},'errors':{}}
        items=discover();new=0
        for item in items:
            key=item['signature']
            if key in state['sources']:continue
            try:
                state['sources'][key]=import_one(item);state['errors'].pop(key,None);new+=1
                print('IMPORTED',item['name'],flush=True)
            except Exception as e:
                state['errors'][key]=str(e);save(state);raise
            save(state)
        state.update(updated=time.time(),discovered_formal_runs=len(items),registered_runs=len(state['sources']),last_scan_new_runs=new)
        save(state);print('SYNC',len(items),'formal,',new,'new,',len(state['errors']),'errors',flush=True)
if __name__=='__main__':main()
