"""Index the frozen OOF artifacts once both queues are complete."""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'reproduction/results/textzoom'
MAIN=DATA/'oof-20261118'
EXT=DATA/'oof-extended-20261118'
RUNS=ROOT/'reproduction/runs'
OUT=MAIN/'结档说明.md'


def read(path):
    return json.loads(path.read_text())


def atomic(path,text):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def report():
    primary=read(MAIN/'results.json')
    state=read(EXT/'queue.json')['state']
    done=len(list((RUNS/'textzoom-oof-extended-20261118').glob('*/completed.json')))
    complete=state=='complete' and done==30
    text=['# SVTRv2 Tiny · TextZoom 五折结档','',
          f'主批 15/15。扩展 {done}/30。'+('两批汇总已完成。' if complete else '当前为结档准备。'),
          '', '## 主批决定','',
          f'按冻结规则保留 **{primary["choice"]}（原版单路 Tiny）**。主指标为完整词准确率，同时要求 CER 不升。',
          '', (MAIN/'结果.md').read_text().split('## TextZoom 五折交叉拟合')[-1].removeprefix('# TextZoom 五折交叉拟合').strip(),
          '', 'Tiny 蒸馏的词准增量五折均为正，CER 点估计略升，未达到双指标规则。Reverse 的 CER 五折都降低，词准区间跨零。',
          '', '## 扩展对照','']
    if complete:
        assert read(EXT/'results.json')['samples']==primary['samples']
        text += [(EXT/'结果.md').read_text().removeprefix('# TextZoom 五折扩展实验').strip(),
                 '', '扩展属于探索比较。单项区间未作多重比较校正，扩展结果不改写主批的冻结规则。']
    else:
        text.append('SAFM、LSK、二者串联、固定 LR＋HR、同图双 LR 和后层 DyT，待 30 次正式训练全部结束后统一出表。')
    text += ['', '## 证据范围及文件索引','',
             '- 本轮使用 17,359 张现有训练来源图像。场景标识缺失，以图像及近重复组作代理。每折每臂一个相同种子，区间条件于五个模型。',
             '- 官方 Test4373 历史结果为已观察参考。冻结流程的交叉拟合证据仍需独立来源验证。',
             '- 主批协议、折清单、折内 MR 校准、逐图历史复核和汇总均在本目录。扩展协议与汇总在相邻 oof-extended-20261118 目录。',
             '- 最终权重、配置、日志与逐图 heldout.jsonl 保留在 reproduction/runs 下对应两批目录。']
    if complete:
        checks=[]
        for directory in (MAIN,EXT):
            checks.extend(p for p in directory.glob('*.json') if p.name not in ('failures.json','queue.json'))
        for dirname in ('textzoom-oof-20261118','textzoom-oof-extended-20261118'):
            for folder in sorted((RUNS/dirname).iterdir()):
                checks.extend(folder/name for name in ('config.json','heldout.jsonl','completed.json'))
        rows=[]
        for path in sorted(checks):
            with path.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            rows.append(f'{digest}  {path.relative_to(ROOT)}')
        atomic(MAIN/'结档清单.sha256','\n'.join(rows)+'\n')
        text.append('- 结档清单.sha256 可复查协议、配置与逐图预测的校验值。')
    atomic(OUT,'\n'.join(text)+'\n')
    return complete


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    while True:
        if report() or not args.watch:
            break
        time.sleep(30)
