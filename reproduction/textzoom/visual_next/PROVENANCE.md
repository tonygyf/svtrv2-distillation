# 下一模块与三GPU分工

GPU1：原SAFM64 + 已有LR→MR→HR辅助课程，主LR全程保留，监督各0.5；不再调整SAFM宽度或池化。GPU2/3：单LR的LSK空间选择 / 全局选择对照，各种子42、43、44，30轮3900步。

LSK来自论文 Large Selective Kernel Network for Remote Sensing Object Detection (ICCV2023)，扩展版本 LSKNet: A Foundation Lightweight Backbone for Remote Sensing (IJCV2024, DOI10.1007/s11263-024-02247-9)。官方代码 https://github.com/zcablii/LSKNet ，模块取 mmrotate/models/backbones/lsknet.py 的LSKblock。保留5x5与7x7 dilation3及空间选择，不改为宽度卷积，不复制或替换backbone。

lsk.py中LSKblock保留上游实现；GlobalLSKblock是本项目对照，只将sigmoid门在空间上取均值后广播，仍输入依赖、全部参数训练，不能称为静态卷积或参数量对照以外的完整消融。两者同一初始化。CC-BY-NC-4.0许可证仅适用上游派生文件，不将其宣称为Apache代码；完整条款见LICENSE-LSKNet。

仅复用原识别器权重，不使用遥感LSKNet整网权重，不宣称复现原论文OCR效果或提出原创LSK模块。固定Last，开发集探索，不跑Test/ESTR。SAFM+Reverse只与已有Reverse严格配对，不能把双分支与单LR直接当作等算力。

来源锁定：
```json
{
  "repo": "zcablii/LSKNet",
  "commit": "4671650cb38830370d63df81078338c2a3b8eb58",
  "files": [
    "LICENSE",
    "README.md",
    "mmrotate/models/backbones/lsknet.py"
  ],
  "source_sha256": "11e8c4cfde260c2ac47930a91d73c593248da2d27a371fe639db567ea0130901"
}
```
