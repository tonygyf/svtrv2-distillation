"""Native local SwanLab curves and final ECharts, reusing the existing project."""
import json
import sys
import time
import swanlab
from pathlib import Path
from reproduction.textzoom.structure_aux.swan import DEST, SETTINGS
LABELS={'Next-lsk':'LSK空间选择Neck','Next-lsk_global':'LSK全局选择·等参数对照','Next-safm_reverse':'SAFM64＋反向辅助课程'}


def publish():
    from pyecharts.charts import Bar
    from pyecharts import options as opts
    from statistics import mean
    root=Path(__file__).resolve().parents[3]
    rows=json.loads((root/'reproduction/results/textzoom/visual-neck/comparison.json').read_text())['rows']
    methods=sorted({r['method'] for r in rows})
    run=swanlab.init(project='svtrv2-structure',name='Step3·视觉Neck固定Last对比',group='Step3·视觉Neck20261117',
        mode='local',log_dir=str(DEST),settings=SETTINGS)
    try:
        for key,title in [('word','词准确率↑'),('cer','CER↓')]:
            values=[mean(r[key] for r in rows if r['method']==m) for m in methods]
            bar=Bar().add_xaxis([LABELS[m] for m in methods]).add_yaxis(title,values)
            bar.set_global_opts(title_opts=opts.TitleOpts(title='Dev837 · '+title),yaxis_opts=opts.AxisOpts(name='%'))
            run.log({'最终对比/'+title:swanlab.ECharts(bar,caption='固定Last；探索性；逐种子结果见comparison.csv')})
        run.finish()
    except Exception:run.finish(state='crashed');raise


def main():
    if sys.argv[1]=='--summary':publish();return
    folder=Path(sys.argv[1])
    for _ in range(120):
        if (folder/'config.json').exists():break
        time.sleep(1)
    cfg=json.loads((folder/'config.json').read_text())
    run=swanlab.init(project='svtrv2-structure',name=LABELS[cfg['method']]+f" · s{cfg['seed']}",group='Step3·视觉Neck20261117',
        mode='local',log_dir=str(DEST),settings=SETTINGS,config=cfg,description=('SAFM64+反向辅助课程；主LR全程，辅助LR→MR→HR；各0.5监督' if cfg['method']=='Next-safm_reverse' else '单LR官方对齐；LSK空间/全局选择等参数对照')+'；固定Last；曝光Dev探索；无KD')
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
