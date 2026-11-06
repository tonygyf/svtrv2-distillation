# MSR复现核查：2026-11-06

结论：最初标准STR检查点评估使用官方比例数据集；后续TextZoom配对入口改用了固定32×128，未复用官方MSR。模型架构和权重加载成功，不等于每个新增任务入口均完整沿用官方输入协议。此前把TextZoom固定输入结果笼统称为完整SVTRv2复现不准确。

## 证据路径

- `reproduction/evaluate.py:43-46`：RatioDataSetTVResizeTest + build_dataloader；数据集根据比例分组、官方base_shape、BICUBIC、[-1,1]处理。
- `weights/tiny/config.yml`：原权重的Train/Eval均RatioDataSetTVResize、padding:false，max_ratio12。
- `reproduction/textzoom/data.py:23-26`：新增Pairs统一PIL resize(128,32)。它绕过官方数据加载器，虽然模型仍由ctc_model严格加载官方CTC权重。
- TextZoom E1-lrft/T-hrft config都明确记录RGB bicubic32×128；这是已有实验的实际协议，而非日志误记。

## 官方行为逐项核对

- round(W/H)，截断到1..12；四档基础H×W为64×64、48×96、40×112、32×128，大比例为32×(32r)。边界使用Python/NumPy的偶数舍入，恰好2.5等边界不能简单按半开区间替代实现。
- 官方此配置padding=false，并不是精确保原比例后补白，而是按比例档缩放到档位尺寸，减少形变。base_shape配置内是W,H，本文表述为H,W。
- 官方比例采样分组、可变batch；新分支固定逻辑batch128，尾批按形状拆微批后加权，梯度更新次数固定3900。此处也非逐项复刻官方训练sampler。
- 当前实际logits时间维作为CTC input_length；无Padding，所有组内图像使用全部时间步，不存在把Padding时间步算进有效长度的问题。

## CPU逐像素核对

脚本audit_msr.py扫描16522训练/837开发图尺寸；抽查75训练+73开发图，覆盖所有出现的尺寸档，ratio模式与官方RecTVResizeRatio(padding=False,max_ratio=12)输出张量最大误差0。

当前九组使用safe_ratio，不是ratio：把64×64统一改为64×96。影响5272张训练、255张开发图，其他档不变。理由是官方64宽度的16个CTC时间步无法容纳2个训练标签（最少需要17、19步）；但这项适配影响整个档位，不能只描述为两个样本的修复，也不能称为官方原版MSR。开发集在原版MSR下无此不可行目标。

## 结果的资格与限制

HR识别好证明冻结模型有能力，即使固定输入也可能正确，因此不能以准确率高推断MSR启用。之前TextZoom实验并非全部无效：相同固定输入下的E1/E3-B等仍是受控对照；其结论仅针对该协议，不能外推成官方完整MSR基线的结论。

九组继续运行，不更改中途配置。G定位为MSR适配/输入协议对照，不算蒸馏创新；R/A/K在同safe_ratio条件下可以比较增量，但正式主表仍需补齐明确标注的官方MSR基线，并处理两个CTC不可行样本的公平规则。不能把固定尺寸切换适配MSR获得的提升计入新算法贡献。

没有新跑测试集，没有重新挑选Best，没有修改历史正式训练或正在运行的配置。
