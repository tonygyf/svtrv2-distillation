"""Native local SwanLab curves and final ECharts, reusing the existing project."""
import json
import sys
import time
import swanlab
from pathlib import Path
from reproduction.textzoom.structure_aux.swan import DEST, SETTINGS
LABELS = {'original': '原版·单低清', 'reverse': '反向课程',
          'tiny': '反向课程＋Tiny蒸馏', 'fused': '反向课程＋SAFM＋LSK'}

def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name='主线·长训·'+LABELS[cfg['method']]+f" · s{cfg['seed']}",group='Dev837·F1长训',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description=LABELS[cfg['method']])
    offset=0
    try:
        while True:
            path=folder/'events.jsonl'
            if path.exists():
                with path.open() as f:
                    f.seek(offset)
                    while True:
                        pos=f.tell();line=f.readline()
                        if not line:break
                        try:r=json.loads(line)
                        except json.JSONDecodeError:f.seek(pos);break
                        offset=f.tell();values={}
                        if r['event']=='train':values={'训练/'+k:r[k] for k in ('lr','grad_norm','ctc_loss','sgm_loss','kd_loss','auxiliary_loss') if k in r}
                        elif r['event']=='validation':values={'开发/词准确率_percent':r['metrics']['accuracy'],'开发/CER_percent':r['metrics']['cer'],'开发/F1_percent':r['metrics']['f1'],'开发/下降窗口':r['decline_epochs']}
                        if r['event']=='train' and 'auxiliary_supervised_loss' in r:values['训练/辅助监督损失']=r['auxiliary_supervised_loss']
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
