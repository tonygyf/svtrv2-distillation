"""Native local SwanLab curves and final ECharts, reusing the existing project."""
import json
import sys
import time
import swanlab
from pathlib import Path
from reproduction.textzoom.structure_aux.swan import DEST, SETTINGS
LABELS={'Boundary-boundary':'主线·字符分隔辅助','Boundary-control':'主线·同数据无分隔对照'}


def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='字符实例分隔20261118',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description='保留SAFM＋LSK＋Reverse；同训练转写合成图及监督预算；仅边界辅助权重0.1/0不同；字符坐标已知；seed42探索')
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
                        if r['event']=='train':values={'训练/'+k:r[k] for k in ('lr','grad_norm','neck_grad_norm','supervised_loss','ctc_loss','sgm_loss')}
                        elif r['event']=='validation':values={'开发/词准确率_percent':100*r['metrics']['accuracy'],'开发/CER_percent':100*r['metrics']['cer']}
                        if r['event']=='train' and 'auxiliary_supervised_loss' in r:values['训练/辅助监督损失']=r['auxiliary_supervised_loss']
                        if r['event']=='train':
                            values.update({'训练/'+k:r[k] for k in ('synthetic_loss','boundary_loss') if k in r})
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
