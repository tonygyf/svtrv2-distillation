import json
from reproduction.textzoom.fused_necks.run import ROOT,save
from .run import OUT,JOBS,folder_for


def main():
    rows=[]
    for job in JOBS:
        folder=folder_for(job);r=json.loads((folder/'completed.json').read_text());assert r['global_step']==3900 and not r['smoke']
        rows.append(dict(route=job['route'],method=job['method'],seed=42,word=100*r['last']['accuracy'],cer=100*r['last']['cer']))
    for route,control,candidate in [('boundary_next','control','boundary'),('warm_replace','reset','convglu')]:
        a=next(r for r in rows if r['route']==route and r['method']==candidate);b=next(r for r in rows if r['route']==route and r['method']==control)
        a['word_vs_control_pp']=a['word']-b['word'];a['cer_vs_control_pp']=a['cer']-b['cer']
    # Shared exposure checks are within each route only.
    for route in ('boundary_next','warm_replace'):
        jobs=[j for j in JOBS if j['route']==route]
        data=[[json.loads(line) for line in (folder_for(j)/'events.jsonl').read_text().splitlines() if json.loads(line)['event']=='transfer_epoch'] for j in jobs]
        fields=['sample_order_sha256','augmented_input_sha256','infeasible_ids']
        if route=='boundary_next':fields+=['auxiliary_input_sha256','synthetic_input_sha256']
        assert all(len(x)==30 for x in data)
        assert all(all(a[k]==b[k] for k in fields) for a,b in zip(*data)),route
    save(OUT/'comparison.json',dict(rows=rows,within_route_inputs_verified=True,single_seed=True,selection='fixed Last; Dev837 exploration only'))
    names={'control':'同合成数据对照','boundary':'字符分隔辅助','reset':'原FFN拟合预热','convglu':'ConvGLU拟合预热'}
    lines=['# 两条路线：下一批结果','','固定seed42、30轮3900步；单种子探索，无Test/ESTR。','', '|路线|方法|词准%|CER%|','|---|---|---:|---:|']
    for r in rows:lines.append(f"|{r['route']}|{names[r['method']]}|{r['word']:.3f}|{r['cer']:.3f}|")
    lines+=['','主线同合成数据/监督预算对照用于判断分隔监督增量；与旧基线比较还混有新增合成数据及计算。替换线先增加300步模块输出拟合，不能称完整官方预训练，也不能忽略额外预算。保留打平和小幅收益，指标权衡单列；不自动追加模块或种子。']
    (OUT/'中文结果.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
