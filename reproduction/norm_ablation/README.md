# 归一化插槽跨结构验证 · 骨架

SMTR × FocalSVTR 得到的命题：**注意力解码器里，内容/KV 端归一化是承重位置，
Query 端较轻；用 DyT 替换承重端有效**（SMTR 正式 LTB 诊断：配对 +2.34 pp，
三桶全正；LTB-dev 三种子 +2.02 pp）。本目录把同一方法学搬到 OpenOCR 家族
的其他解码器上，检验它是不是共性规律。

## 阶段 1 · 推理消融（不训练，一张卡几分钟一轮）

对冻结权重逐个插槽做同图配对评测：LayerNorm → Identity，比较整词准确率。
SMTR 侧的同款结果：视觉端 −68.75、内容端 −18.13、Query 端 −5～−14（消融集宏平均）。
判定：若 ≥3 个架构复现“内容/vision 端掉点远大于 query 端”，承重模式成立。

```bash
# 1) 扫描某个解码器的全部归一化节点（CPU 即可，确认 slots.py 的登记项）
python reproduction/norm_ablation/run_ablation.py --mode scan \
  --config configs/rec/parseq/svrtv2_parseq.yml --decoder parseq

# 2) 配对消融（占卡；run_eval 待接线，见脚本内 TODO）
python reproduction/norm_ablation/run_ablation.py --mode ablate \
  --config configs/rec/parseq/svrtv2_parseq.yml --checkpoint <best.pth> \
  --decoder parseq --slots norm_c norm_q --swap identity
```

## 阶段 2 · DyT 替换三种子（每模型每种子约一天）

在阶段 1 找到的最重插槽上 LayerNorm → DyT，按 cppd 项目的 TextZoom 三种子
协议（seed42/43/44、同预算配对）微调。判定：三种子均值追平或超过同种子
原结构，且方向与 SMTR 一致。

## 插槽登记状态（2026-12-01 scan 实测）

`scan` 模式已在 CPU 上跑通全部七个解码器，结果存 `results/scan-*.json`，
登记路径带 `*` 通配层号；`selftest.py` 验证了展开、DyT 形状、swap 键不变与恢复。

| 解码器 | 解码器内 LN 数 | 可检验的命题 | 说明 |
|---|---|---|---|
| PARSeq | 5 | **query vs content 端直接对照** | norm_q / norm_c / norm1 / norm2 / final，唯一与 SMTR 前置 norm 布局一致 |
| NRTR | 6 | 残差 post-norm → DyT | norm1/2/3 均为 post-norm，无 KV 端插槽 |
| MATRN | 12 | 残差 post-norm → DyT | 语言支复用 NRTR TransformerBlock，另有 semantic_visual 支 |
| ABINet | 8 | 残差 post-norm → DyT | 语言解码器 = NRTR post-norm |
| CDistNet | 19 | 残差 post-norm → DyT | MDCDP 三流 + positional_branch，端别需按流确认 |
| CPPD | 10 | 残差 post-norm → DyT（NAR 数据点） | 注意力内部无前置 norm |
| SAR | **0** | **不可检验** | 解码器内没有任何 LayerNorm，记为负数据点 |

结论预判的诚实版：**只有 PARSeq 能做“内容/KV 端承重”的直接迁移检验**；
其余模型只能检验“残差 norm 换 DyT 是否仍有效”这个较弱命题。这本身是有价值的
分层结论——KV 端前置 norm 只存在于 DETR 式解码器（SMTR/PARSeq）。


## 诚实地写

- `run_ablation.py` 的 eval 接线（tools/engine.trainer + 逐图 CSV）尚未验证，
  卡空出来后先在 PARSeq 上跑通再批量。scan / 插槽展开 / swap / 恢复已过自检。
- CPPD 的归一化是残差式，没有 SMTR 那种前置 KV norm——它只能回答
  “NAR + 残差 norm 换 DyT 是否有效”，不能直接支持“KV 端承重”。
- SAR 解码器没有任何归一化层，不参与本命题（负数据点，已记录）。
- 评测数据沿用各模型仓库现成管线（TextZoom Dev837 / Common / U14M），
  口径在各结果文件里单独标注，不和 SMTR 的 LTB 数字混排。

## 自检命令

```bash
docker run --rm --user $(id -u):$(id -g) -v "$PWD:/workspace" -w /workspace \
  --entrypoint python svtrv2-distillation:recovery-20261030 \
  reproduction/norm_ablation/selftest.py
```
