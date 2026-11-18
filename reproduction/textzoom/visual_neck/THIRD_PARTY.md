SAFM、CCM及按通道归一化参考 Long Sun、Jiangxin Dong、Jinhui Tang、Jinshan Pan，Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution，ICCV 2023。

官方代码：https://github.com/sunny2109/SAFMN ，固定 1a412066e927da640bc7e2a53ea60f9ffc134241，basicsr/archs/safmn_arch.py。作者仓库 LICENSE/README.md 标示 Apache-2.0，完整条款保留为 LICENSE-SAFMN。

本项目适配：仅提取空间调制/通道混合机制；池化高度与宽度下限为1；加入256→64→256残差瓶颈，末投影零初始化；与参数量完全相等的普通局部卷积Neck对照。未移植SR重建器，未使用原SR权重，不是完整SAFMN复现，也不预先宣称原创结构或识别收益。
