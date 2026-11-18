"""Score the matched extension arms on precisely the same held-out images."""
import json
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.oof.report import rows, compare
from reproduction.textzoom.oof.split import OUT as BASE
from .plan import OUT, RUNS, ANCHORS, ARMS, COMPARISONS


def main():
    protocol=read(OUT/'protocol.json')
    assert sha(BASE/'protocol.json')==protocol['anchor_protocol_sha256']
    assert sha(BASE/'folds.json')==protocol['folds_sha256']
    manifest=read(BASE/'folds.json')['records']
    groups={r['sample_id']:r['group'] for r in manifest}
    folds={r['sample_id']:r['fold'] for r in manifest}
    ids=sorted(folds)
    datasets={a:{} for a in ('original','reverse',*ARMS)}
    scores={}
    for arm,dataset in datasets.items():
        for fold in range(5):
            path=(RUNS if arm in ARMS else ANCHORS)/f'fold{fold}-{arm}'
            done=read(path/'completed.json')
            original=read(ANCHORS/f'fold{fold}-original'/'completed.json')
            assert done['epochs']==30 and not done['smoke'] and done['global_step']==original['global_step']
            current=rows(path/'heldout.jsonl')
            assert set(current)=={k for k in ids if folds[k]==fold}
            dataset.update(current)
            if arm in ARMS:
                reference='reverse' if arm in ('safm','lsk','safm-lsk') else 'original'
                ref=ANCHORS/f'fold{fold}-{reference}'/'events.jsonl'
                paths=[path/'events.jsonl',ref]
                events=[[e for e in map(json.loads,p.read_text().splitlines()) if e['event']=='transfer_epoch'] for p in paths]
                fields=['sample_order_sha256','augmented_input_sha256']
                if reference=='reverse':
                    fields.append('auxiliary_input_sha256')
                assert len(events[0])==len(events[1])==30
                assert all([e[key] for e in events[0]]==[e[key] for e in events[1]] for key in fields)
        entries=list(dataset.values())
        scores[arm]=dict(word=100*sum(r['correct'] for r in entries)/len(entries),
                         cer=100*sum(r['edits'] for r in entries)/sum(len(normalize(r['ground_truth'])) for r in entries))
    results={a+' vs '+b:compare(datasets[a],datasets[b],ids,groups,folds) for a,b in COMPARISONS}
    save(OUT/'results.json',dict(scores=scores,comparisons=results,samples=len(ids)))
    text=['# TextZoom 五折扩展实验','','原方案不变。以下为九项预设探索性比较。区间按折内近重复组重采样。','',
          '| 方法 | OOF 词准 % | OOF CER % |','|---|---:|---:|']
    text += [f"| {arm} | {m['word']:.3f} | {m['cer']:.3f} |" for arm,m in scores.items()]
    text+=['','| 比较 | 词准变化及 95% 区间（pp） | CER 变化及 95% 区间（pp） |','|---|---:|---:|']
    for label,r in results.items():
        cells=[f'{point:+.3f} [{lo:+.3f}, {hi:+.3f}]' for point,(lo,hi) in zip(r['delta'],r['ci95'])]
        text.append('| '+' | '.join([label,*cells])+' |')
    (OUT/'结果.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    main()
