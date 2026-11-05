"""Official SwanLab ECharts API builds final-metric charts, never one-point lines."""
import json
import swanlab
from pyecharts import options as opts

def specs(rows):
    labels=[r['model']+' ['+r['checkpoint_kind']+']' for r in rows]
    result={}
    for key,field,title in [('accuracy','accuracy','词准确率 %'),('cer','cer','CER %')]:
        selected=[(label,r[field]) for label,r in zip(labels,rows) if r.get(field) is not None]
        chart=swanlab.echarts.Bar().add_xaxis([x[0] for x in selected]).add_yaxis(title,[round(x[1],3) for x in selected])
        chart.set_global_opts(xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=25,font_size=10)),yaxis_opts=opts.AxisOpts(name=title),legend_opts=opts.LegendOpts(is_show=False),toolbox_opts=opts.ToolboxOpts(is_show=True))
        result[key]=json.loads(chart.dump_options())
    return result
