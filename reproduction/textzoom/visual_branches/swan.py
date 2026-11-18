"""Native SwanLab curves for explicitly labelled paper-inspired adaptations."""
import json
import sys
import time
from pathlib import Path
import swanlab
from reproduction.textzoom.structure_aux.swan import DEST,SETTINGS
LABELS={'Branch-freq':'频率感知融合·适配','Branch-fusion':'简单跨尺度融合·对照',
    'Branch-glyph':'规范字形预测与对齐·适配','Branch-glyph_aux':'仅规范字形监督·对照'}


def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    deployment='推理仅原Tiny' if cfg['method']=='Branch-glyph_aux' else '训练与推理使用新Neck'
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='Step3·视觉Neck20261117',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description='论文启发型适配，非原方法复现；单LR；固定Last；'+deployment)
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
                        if r['event']=='train':values={'训练/'+k:r[k] for k in ('lr','grad_norm','neck_grad_norm','supervised_loss','ctc_loss','sgm_loss','auxiliary_loss')}
                        elif r['event']=='validation':values={'开发/词准确率_percent':100*r['metrics']['accuracy'],'开发/CER_percent':100*r['metrics']['cer']}
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
