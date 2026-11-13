# 论文方法与协议：按实际源码核对

本文是代码事实说明，不是相关工作查新，也不将项目候选名字视为已发表方法。主任务是**低分辨率**STR；低照度仅是已暴露ESTR60上的补充观察。

## 1. 四类实验必须分开

| 协议 | 实际组成 | 论文资格 |
|---|---|---|
| U：初始Union14M双阶段实验 | Tiny随机初始化；Base固定教师；同一MSR图像；CTC20轮后SGM20轮；KD/RLD/SKD的帧/样本关系适配 | 单独历史附录，不能并入TextZoom HR→LR主表 |
| P0：TextZoom旧协议 | 官方预训练Tiny的CTC推理子网；32×128；CTC按GT长度归一化；AdamW全部参数衰减；lr=1e-4+Cosine；无SGM/官方增强 | 历史探索附录；不能与恢复官方组件后的模型作严格方法排名 |
| PG：几何/恢复实验 | CTC-only底座；自定义比例、安全最小宽、恢复R/退化A等开关 | 工程探索附录；G不作为原创MSR，增加部署模块的结果不与原Tiny同结构结果混列 |
| P1：官方组件对齐的TextZoom微调 | 原Tiny训练图含SGM；官方MSR/增强/监督损失/优化器；固定配对适配器、batch128、30轮3900步 | 当前主文可用底座；仍不是完整官方Union14M预训练复现 |

固定upstream：`1ccfc6ee6161f7133b192e16af3a9265273997ba`。当前`openrec/ tools/ configs/`跟该固定版本的受跟踪文件差异另见审计JSON。官方源码一致不等于数据适配和采样全过程一致。

## 2. 模型、输入和监督

- `reproduction/common.py:ctc_model`把`decoder.ctc_decoder.*`映射为`decoder.*`，只丢弃`decoder.gtc_decoder.*`，严格加载其余权重；FRM仍在RCTCDecoder内。
- `reproduction/textzoom/aligned/components.py:official_components`恢复完整Tiny训练图，并将推理设为CTC支路。训练使用SGM，部署原Tiny encoder+RCTC，参数数目5,128,255。
- 教师由官方Tiny/Base权重加载后`eval().requires_grad_(False)`；训练入口捕获`decoder.fc`的softmax前logits。构造教师后恢复学生随机状态。可训练结构与冻结证据逐实验读取，不能只凭配置里的描述字符串判断KD是否实际开启。
- P1的MSR来自`RatioDataSetTVResize.resize_norm_img`：原始LR比例四舍五入并截到1–12；宽高档为64×64、48×96、40×112、其后32×(32r)。无padding；HR使用配对LR所选档位。此处是官方方法的配对适配，不能叫新增创新。
- PARSeq只施加于主LR；几何拒绝时回退同一原图并记录，而非随机换样本。固定逻辑batch128，以形状微批处理。MR由已MSR的HR按3/16双三次下采样再上采样得到，最低各边4像素，antialias=True、clamp[-1,1]；**不是HR/LR像素混合**。

设NLL为 \(\ell(x,y)=-\log P_{CTC}(y\mid x)\)。P0监督为批均值 \(\ell/\max(1,|y|)\)；P1官方监督为

\[
 L_{sup}=0.1L_{CTC,raw}+L_{SGM}.
\]

`openrec/losses/ctc_loss.py`使用`reduction='none'`后批均值，没有按GT长度除法。形状微批的CTC按图片数占比聚合，SGM按子串token数占比聚合，详见`domain_transfer/train.py:supervised_loss`。P1 AdamW峰值为`0.00065×128/1024=8.125e-5`，偏置和归一化参数按官方规则免衰减；OneCycle预热1.5轮；BF16训练，clip=5。推理FP32。

## 3. TextZoom主线的KD究竟是什么

令教师逐帧分布为 \(q_T\)，独立采样路径 \(\pi_{ik}\sim q_T\)，CTC折叠 \(y_{ik}=B(\pi_{ik})\)，K=4。实际代码为

\[
 d_i=\frac1K\sum_{k=1}^{K}
 \frac{-\log P_S(y_{ik}\mid x_i^{LR})}{\max(1,|y_{ik}|)}.
\]

这是一种**长度重加权的Monte Carlo采样转写目标**，不是精确序列分布交叉熵，也不是逐帧KL；不能不加说明地叫“原论文标准KD”。空采样转写仍允许，分母截为1。分母是每条采样转写的长度，不是教师贪心转写长度。

E3-B另有独立置信度：先取贪心CTC转写 \(\hat y_i\)，再算

\[
 c_i=\exp\!\left(\frac{\log P_T(\hat y_i\mid x_i^{HR})}{\max(1,|\hat y_i|)}\right),\quad
 L_{KD}=\frac{\sum_i c_i d_i}{\max(\epsilon,\sum_i c_i)}.
\]

E2不加置信度；E3-A将c改成训练GT归一化后判断的教师正确性0/1。c与采样均detach；E3-B不是平均最大softmax。P1以逻辑batch的全局置信度分母聚合微批。蒸馏系数第一轮线性升至1，随后固定。双分支课程总目标是

\[
 \tfrac12L_{sup}(x^{LR})+\tfrac12L_{sup}(x^{aux})+\lambda(t)L_{KD}.
\]

KD只作用于主LR，KD项本身**没有再乘0.5**。额外教师前向增加计算，3900步匹配不等于FLOPs匹配。学生主辅共享参数，Dual LR使用**同一增强张量**的两次训练态随机前向，不是独立两次图像增强。

代码源头：`train.py:ctc/sequence_kd`、`reliability.py:sequence_confidence/weighted_mean`、`base_curriculum/train.py`。已有来源追溯记录说明由当时Codex工具写入；Git署名不等于实际代码作者。AI来源不构成损失正确或错误的证明。

## 4. 变体目录：不能把配置数量当独立算法数

| 实现家族 | 实际变化与代码 | 使用边界 |
|---|---|---|
| E2/E3-A/E3-B | 上述采样转写目标，分别无权重/正确性/转写概率置信度 | 各协议独立报告，主文集中P1 |
| DLRG | `dlrg.py:character_loss`：以教师贪心转写的字符occurrence为锚，HR/LR分别算detach的CTC状态后验，池化全词表概率后KL；字符权重为教师池化目标类概率 | blank时间状态不池化，但blank仍是概率类；未验证失败源于“CTC非线性” |
| TAG | `tag.py`：GT归一化CTC NLL定义优势 \(g=\max(0,1-\exp(n_T-n_S))\)；分子cg，分母仍sum(c) | 会降低总KD强度；不是纯样本重分配 |
| E5-FD | `feature_distillation.py`：最后encoder网格按通道余弦，空间均值，原置信度加权；必要时教师特征插值 | 相同尺寸不证明语义对应；一个配置无收益不等于所有特征KD无效 |
| APCRD/Cap/Full | `transfer_control.py`及各训练入口：5轮关闭、10轮余弦升、10轮保持、5轮减弱；投影负内积KD梯度，或仅限制范数 | 原始梯度处理不保证AdamW更新后监督下降；部分旧StudentMonitor只记录未控制，按实际入口参数报告 |
| AGRD/残差 | `agrd.py`与相应cache/train：局部空间匹配、识别梯度敏感度和残差预测 | 旧协议且可能增加推理分支，独立附录；不混为原Tiny教师KD |
| CCSD | `ccsd.py:margin_loss`：GT与困难候选的CTC log-prob间隔除以GT长度，SmoothL1模仿教师间隔 | N-best候选与采样CE不同，单种子不支持稳定优越 |
| 课程/教师接力 | `staged_aux/ order_controls/ endpoint_controls/`及旧staged_transfer | 旧方案替换目标域，新方案LR全程保留；顺序、终点、曝光量不同 |
| 自适应质量 | `explore70`相关入口依据上一轮训练难度分配辅助质量，对照保留等曝光打乱 | 是辅助监督选择，不自动等于蒸馏 |
| 去采样长度除法 | `length_intervention/loss.py`保留K4、c和warmup，改成raw NLL乘固定alpha=0.1990698466 | alpha用初始训练子集梯度RMS校准；不是全程强度相等或完全隔离所有优化差异 |
| 长度矩 | `moment_kd/loss.py`保留旧KD，加入 \(m(p)=\sum_t\sum_{k>0}p_t(k)(1-p_{t-1}(k))\)，首帧前驱0；与教师期望长度SmoothL1 | 是独立CTC路径模型下折叠字符数期望，不是贪心输出长度；gamma=1.13423319、beta=0.57909725，训练子集校准 |
| 条件采样KD | `conditional_kd/loss.py`仅接受比当前学生贪心转写训练token编辑距离更低的采样目标 | 仍除原K和sum(c)，拒绝会降低强度；单种子未过门槛 |
| 同图一致性 | `drop_path/consistency_loss.py`：两次随机前向的逐帧对称KL，帧/逻辑batch均值，含blank | 无外部教师；相同输入时间轴不意味着尖峰天然语义对齐；lambda=0.2078792456，只用训练batch校准 |
| blank解码干预 | `analysis/blank_audit/core.py`：锁定train1024，用b∈[0,10]降低blank，匹配对应无KD训练预测总字符数 | 全扫描非单调CTC变化点；固定b转移到Dev/ESTR，不是训练损失或已验证新算法 |

### 初始RLD/SKD适配另列

`reproduction/losses.py`是U协议：同图教师GT强制对齐、blank/text分组均衡。KD使用温度4的逐帧KL；RLD使用SC/MC；SKD把GT对齐文本帧的非blank logits池化成每图向量，Gram差经协方差白化。RLD+SKD不额外重复KL。论文/参考代码差异已记在`reproduction/docs/protocol.md`。

这些均是分类方法的CTC适配，不能称原分类任务指标复现，也不能和后来TextZoom的K4转写目标当成同一种“普通KD”。同图Union14M与配对HR→LR的输入设置不同，观察到的漏字规律不能直接跨协议外推。

## 5. 评价与模型选择

- 预测和GT统一ASCII字母数字、转小写。词准为整词完全一致；CER为全体S+D+I除以全体GT字符数，不是逐词CER均值，也不是官方norm_edit_dis。
- 本次核对Dev有11个归一化后空GT、Test有4个、Train有114个。它们仍保留在原始主指标；空归一化文本不能被解释成模型走了全blank路径。需要报告既有敏感性分析，不能事后删样本改善主结果。
- Last为固定预算；Best为每轮Dev词准首次严格最大值，不是按测试集或最低CER挑选。按Dev词准选出的Best，其CER不必优于Last。
- 同种子配对；图像bootstrap共享图片ID、先平均种子，不把多种子预测当独立图片；交叉bootstrap另报。小种子数、场景依赖、多重尝试和数据分数暴露限制推断。
- 所有Test/ESTR结果明确“已暴露数据统一复核”，不写盲测。尚未确认的跨源独立性、跨架构普适性和因果根因，不通过论文措辞补齐。
