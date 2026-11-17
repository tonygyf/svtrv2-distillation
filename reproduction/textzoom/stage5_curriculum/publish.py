"""Final native SwanLab ECharts: avoid one-point final metrics as line charts."""
import json
import statistics
from pathlib import Path
import swanlab
from pyecharts.charts import Bar
from pyecharts import options as opts
from reproduction.textzoom.structure_aux.swan import DEST,SETTINGS
from reproduction.textzoom.stage5_curriculum.swan import LABELS
ROOT=Path(__file__).resolve().parents[3]


def main():
    path=ROOT/'reproduction/results/textzoom/stage5/comparison.json'
    if not path.exists():return
    data=json.loads(path.read_text());rows=data['rows']
    if not rows:return
    methods=sorted({r['method'] for r in rows});names=[LABELS[x] for x in methods]
    run=swanlab.init(project='svtrv2-structure',name='Stage5·三种子汇总',group='Stage5·等预算课程',mode='local',log_dir=str(DEST),settings=SETTINGS,config=dict(report=str(path),selection='Last, Dev837, exploratory'))
    try:
        for key,title in [('word','词准确率↑'),('cer','CER↓')]:
            means=[statistics.mean(r[key] for r in rows if r['method']==m) for m in methods]
            bar=Bar().add_xaxis(names).add_yaxis(title,means).set_global_opts(title_opts=opts.TitleOpts(title='Dev837 · '+title),yaxis_opts=opts.AxisOpts(name='%'),xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=15)))
            run.log({'最终对比/'+title:swanlab.ECharts(bar,caption='固定Last；标准差和配对区间见CSV及中文报告；不是独立测试')})
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
