"""Publish only the aggregated, completed OOF results to SwanLab."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]/'results'/'textzoom'
DESTINATION = HERE/'static'/'oof-summary.html'
LABELS = {
    'original':'原版单路 Tiny', 'reverse':'Reverse', 'tiny':'Reverse＋Tiny 蒸馏',
    'safm':'Reverse＋SAFM','lsk':'Reverse＋LSK','safm-lsk':'Reverse＋SAFM＋LSK',
    'dual-hr':'固定 LR＋HR','dual-lr':'同图双 LR','late-dyt':'Stage 2 DyT',
}
PRIMARY = [('tiny','reverse'),('reverse','original')]


def main():
    primary = json.loads((RESULTS/'oof-20261118'/'results.json').read_text())
    extension = json.loads((RESULTS/'oof-extended-20261118'/'results.json').read_text())
    status = json.loads((RESULTS/'oof-extended-20261118'/'queue.json').read_text())
    assert status['state']=='complete' and primary['samples']==extension['samples']
    scores = primary['arms'] | extension['scores']
    assert set(scores)==set(LABELS)
    comparisons = [(a,b,primary['comparisons'][a+'-'+b]) for a,b in PRIMARY]
    comparisons += [(*key.split(' vs '),value) for key,value in extension['comparisons'].items()]
    assert len(comparisons)==11

    def cell(value, interval):
        return f'{value:+.3f} [{interval[0]:+.3f}, {interval[1]:+.3f}]'

    def table(headers, rows):
        head = ''.join(f'<th scope="col">{html.escape(str(v))}</th>' for v in headers)
        body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows)
        return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

    score_table = table(['方法','OOF 词准 ↑','OOF CER ↓'],
                        [(LABELS[k],f"{scores[k]['word']:.3f}%",f"{scores[k]['cer']:.3f}%") for k in LABELS])
    paired_table = table(['候选对基线','词准差与 95% 区间','CER 差与 95% 区间'],
                         [(LABELS[a]+' 对 '+LABELS[b],cell(r['delta'][0],r['ci95'][0]),
                           cell(r['delta'][1],r['ci95'][1])) for a,b,r in comparisons])
    fold_table = table(['候选对基线','折','词准差','CER 差'],
                       [(LABELS[a]+' 对 '+LABELS[b],int(fold)+1,f'{word:+.3f}',f'{cer:+.3f}')
                        for a,b,r in comparisons for fold,word,cer in r['per_fold']])
    meth = html.escape(LABELS[primary['choice']])
    page=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TextZoom 五折验证</title>
<style>
:root{{color-scheme:light}}body{{margin:0;background:#fff;color:#263d45;font:14px/1.55 system-ui,sans-serif}}
main{{padding:16px 20px;max-width:1100px;margin:auto}}h1{{font-size:21px;margin:0}}h2{{font-size:15px;margin:18px 0 6px}}
p{{margin:6px 0}}small{{color:#536d75}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #e4eeee;padding:7px 10px;text-align:left;white-space:nowrap}}
th{{background:#edf6f4;color:#234d52}}details{{margin-top:15px}}summary{{cursor:pointer;font-weight:650}}
</style></head><body><main>
<h1>TextZoom 五折验证</h1>
<p><strong>45 / 45 次完成</strong> · {primary['samples']:,} 张折外图像 · 冻结判据保留 {meth}</p>
{score_table}
<h2>同图配对差值（百分点）</h2>
{paired_table}
<details><summary>展开全部逐折差值</summary>{fold_table}</details>
<p><small>区间按折内近重复组配对重采样，条件于五个已训练模型。扩展比较为探索性。本页使用训练来源的折外样本。</small></p>
</main></body></html>'''
    temporary = DESTINATION.with_suffix('.tmp')
    temporary.write_text(page)
    temporary.replace(DESTINATION)


if __name__=='__main__':
    main()
