"""Native local SwanLab curves and final ECharts, reusing the existing project."""
import json
import sys
import time
import swanlab
from pathlib import Path
from reproduction.textzoom.structure_aux.swan import DEST, SETTINGS
LABELS={'WarmReplace-reset':'替换线·FFN拟合预热对照','WarmReplace-convglu':'替换线·ConvGLU拟合预热'}


def main():
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='替换模块初始化20261118',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description='首个FFN在1024张训练LR上拟合冻结原模块300步，再单LR微调3900步；非完整官方预训练；固定Last')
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
                        if r['event']=='train':values={'训练/'+k:r[k] for k in ('lr','grad_norm','module_grad_norm','supervised_loss','ctc_loss','sgm_loss')}
                        elif r['event']=='validation':values={'开发/词准确率_percent':100*r['metrics']['accuracy'],'开发/CER_percent':100*r['metrics']['cer']}
                        if r['event']=='train' and 'auxiliary_supervised_loss' in r:values['训练/辅助监督损失']=r['auxiliary_supervised_loss']
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed')
            time.sleep(5)
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
