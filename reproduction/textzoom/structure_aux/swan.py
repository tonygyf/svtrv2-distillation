"""Live local SwanLab curves, then ECharts bars; no remote account or credentials."""
import argparse
import json
import os
import time
from pathlib import Path
import swanlab

DEST=Path('/home/gyf/experiment_hub/swanlog/svtrv2-alignment')
SETTINGS=swanlab.Settings(interactive=False,probe={k:False for k in ('hardware','runtime','requirements','git','monitor','swanlab')},terminal={'proxy_type':'none'})
LABELS={'Structure-B0':'结构研究·官方监督基线','Structure-B1':'结构研究·HR边缘辅助','Structure-DCTC':'结构研究·独立DCTC'}


def main():
    p=argparse.ArgumentParser();p.add_argument('folder');a=p.parse_args();folder=Path(a.folder)
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text());name=LABELS[cfg['method']]+f" · s{cfg['seed']}"
    run=swanlab.init(project='svtrv2-structure',name=name,group='结构感知研究20261116',mode='local',log_dir=str(DEST),settings=SETTINGS,
        config=cfg,description='Dev837探索性；固定Last；无Test或ESTR评估；原Tiny部署结构不变')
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
                        if r['event']=='train':values={'训练/'+k:v for k,v in r.items() if k in ('lr','grad_norm','supervised_loss','ctc_loss','sgm_loss','auxiliary_loss','lambda_edge')}
                        if r['event']=='validation':values={'开发/词准确率_percent':100*r['metrics']['accuracy'],'开发/CER_percent':100*r['metrics']['cer']}
                        if values:run.log(values,step=r['step'])
            if (folder/'completed.json').exists():break
            if (folder/'failed.json').exists():raise RuntimeError('Training failed; see failed.json')
            time.sleep(5)
        run.finish()
    except Exception:
        run.finish(state='crashed');raise

if __name__=='__main__':main()
