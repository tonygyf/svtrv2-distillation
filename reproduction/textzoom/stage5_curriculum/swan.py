"""Stage5 live curves on the existing native SwanLab backend."""
import json
from pathlib import Path
import time
import sys
import swanlab
from reproduction.textzoom.structure_aux.swan import DEST,SETTINGS
LABELS={'Stage5-Random':'Stage5·等配额随机增强','Stage5-Static':'Stage5·静态难度增强','Stage5-Dynamic':'Stage5·训练反馈动态增强'}


def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='Stage5·等预算课程',mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg)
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
                        if r['event']=='train':values={'训练/'+k:r[k] for k in ('lr','grad_norm','supervised_loss','ctc_loss','sgm_loss')}
                        elif r['event']=='validation':values={'开发/词准确率_percent':100*r['metrics']['accuracy'],'开发/CER_percent':100*r['metrics']['cer']}
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('See failed.json')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
