# SVTRv2 Cross-Decoder Norm Ablation · Quick Start

## 目标
用冻结权重验证 DyT 在三个架构上的效果：
- **PARSeq（DETR 风格）**：能直接测 norm_c（KV 侧）假说
- **NRTR（post-norm 风格）**：测残差侧能否获益
- **MATRN（双分支）**：测跨模态交互

## 前置步骤

### 1. 获取模型权重
```bash
# 下载或从现有项目复用：
# - svtrv2_parseq.pth（DETR 风格基线）
# - svtrv2_nrtr.pth（TRBA 风格）
# - svtrv2_matrn.pth（双分支）

# 或从现有实验中查找：
find /home/gyf -name "*.pth" -path "*parseq*" -o -name "*.pth" -path "*nrtr*"
```

### 2. 检验结构（无GPU）
```bash
cd /home/gyf/svtrv2-distillation

# PARSeq：5个 norm 节点
python reproduction/norm_ablation/run_ablation.py --mode scan \
  --config configs/rec/parseq/svrtv2_parseq.yml \
  --decoder parseq

# NRTR：6个 norm 节点
python reproduction/norm_ablation/run_ablation.py --mode scan \
  --config configs/rec/nrtr/svtrv2_nrtr.yml \
  --decoder nrtr

# MATRN：12个 norm 节点
python reproduction/norm_ablation/run_ablation.py --mode scan \
  --config configs/rec/matrn/svtrv2_matrn.yml \
  --decoder matrn
```

输出：`reproduction/norm_ablation/results/scan-{decoder}.json`

### 3. 冻结单侧测试（GPU 1 GPU）

**步骤 A：PARSeq（query vs content_kv）**
```bash
GPU=1 python reproduction/norm_ablation/run_ablation.py --mode ablate \
  --config configs/rec/parseq/svrtv2_parseq.yml \
  --decoder parseq \
  --checkpoint path/to/svtrv2_parseq_best.pth \
  --slots norm_q norm_c \
  --swap identity
```

期望：
- 移除 norm_q 后精度变化不大
- 移除 norm_c 后精度显著下降（KV 侧加权）
- 若结论与 SMTR 一致 → 高可信

**步骤 B：NRTR（post-norm）**
```bash
GPU=2 python reproduction/norm_ablation/run_ablation.py --mode ablate \
  --config configs/rec/nrtr/svtrv2_nrtr.yml \
  --decoder nrtr \
  --checkpoint path/to/svtrv2_nrtr_best.pth \
  --swap identity
```

期望：
- 若都下降 ~0.5-1pp → 残差侧都加权（普通激活压缩）
- 若无明显变化 → 可能是DETR pre-norm 结构特异

**步骤 C：MATRN（语言 + 视觉分支）**
```bash
GPU=3 python reproduction/norm_ablation/run_ablation.py --mode ablate \
  --config configs/rec/matrn/svtrv2_matrn.yml \
  --decoder matrn \
  --checkpoint path/to/svtrv2_matrn_best.pth \
  --slots language visual \
  --swap identity
```

期望：
- 语言分支（NRTR 风格）：结果与 NRTR 一致
- 视觉分支：可能不同（跨模态交互）

### 4. 结果汇总

每个测试输出：
```
results/
├── parseq/
│   ├── baseline.json              （baseline 精度）
│   ├── slot-decoder.decoder.layers.0.norm_q-identity.json
│   ├── slot-decoder.decoder.layers.0.norm_c-identity.json
│   └── ...
├── nrtr/
│   ├── baseline.json
│   ├── slot-decoder.decoder.0.norm1-identity.json
│   └── ...
└── matrn/
    ├── baseline.json
    ├── slot-decoder.language.decoder.0.norm2-identity.json
    └── ...
```

### 5. 解读

对比 baseline 和 slot 结果：
```python
import json
from pathlib import Path

for decoder in ['parseq', 'nrtr', 'matrn']:
    baseline = json.loads((Path('results') / decoder / 'baseline.json').read_text())
    baseline_acc = baseline['metrics'].get('acc', baseline['metrics'].get('accuracy'))
    
    for slot_file in (Path('results') / decoder).glob('slot-*.json'):
        slot = json.loads(slot_file.read_text())
        slot_acc = slot['metrics'].get('acc', slot['metrics'].get('accuracy'))
        delta = slot_acc - baseline_acc
        print(f"{decoder} {slot['tag']}: {delta:+.4f}")
```

**预期结论**：
- Δ < -0.5pp：该位置加权（移除影响性能）
- Δ ≈ -0.1pp：该位置弱相关或冗余
- Δ ≈ 0pp：该位置不加权

---

## 下一步：DyT 替换测试

若冻结测试确认了加权位置，再跑 `--swap dyt`：

```bash
GPU=1 python reproduction/norm_ablation/run_ablation.py --mode ablate \
  --config configs/rec/parseq/svrtv2_parseq.yml \
  --decoder parseq \
  --checkpoint path/to/svtrv2_parseq_best.pth \
  --slots norm_c \
  --swap dyt
```

期望：
- 在 norm_c 位置用 DyT 替换 LayerNorm
- 若精度提升 +0.5-1.5pp → 支持 DyT 通用假说
- 若无变化 → SMTR 特异，或需要训练微调

---

## 时间预估
- 结构扫描（无 GPU）：< 1 分钟
- 冻结单侧测试（GPU，3 个架构 × 3-6 slots）：~3-4 小时
- DyT 替换测试（如需）：再 +1-2 小时

**建议**：先完成冻结测试（确定假说），再决定是否进入 DyT 微调阶段。
