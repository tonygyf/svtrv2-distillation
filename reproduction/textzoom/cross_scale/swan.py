"""Native local SwanLab curves and final ECharts, reusing the existing project."""
import json
import sys
import time
import swanlab
from pathlib import Path
from reproduction.textzoom.structure_aux.swan import DEST, SETTINGS
LABELS={'Cross-freq':'跨尺度频率融合＋SAFM＋LSK＋Reverse','Cross-plain':'普通跨尺度融合＋SAFM＋LSK＋Reverse'}


def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='跨尺度细节融合20261117',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description='保留SAFM＋LSK＋Reverse，引入stage0浅层细节；动态频率/普通融合；参数不完全匹配；固定Last；Dev837探索；无KD、Test或ESTR')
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
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
