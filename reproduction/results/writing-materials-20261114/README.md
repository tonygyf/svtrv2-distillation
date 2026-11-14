# 写作材料交付（2026-11-14）

下载：`writing-materials-anonymous.zip`。解压后从`README.md`开始。

包含前3项所需材料：294行可用Dev/Test指标、完整缺测清单、五份报告全文、精确损失源码。另附真实组件参数、逐层DropPath、BN、参数分组、原始PDF/PNG分析图、48项文献审计清单及CSV生成表格脚本。

导出覆盖170个完整Dev Last、31个完整Test Last；Test分overall/easy/medium/hard。134行与前次审计主表逐字段一致。三种子共同集合与五种子DropPath集合分表，53次缺源码哈希运行保留但排除主表。文件内MANIFEST记录输入/输出SHA与导出核验结果。

不含权重、数据集和私有Zotero全文；没有新增训练或推理，没有发布匿名仓库。完整本地来源对应表保留在`internal-provenance.json`且不进入ZIP/Git。

重新生成（项目容器内）：`python -m reproduction.analysis.build_writing_materials`。本地展开目录是生成物，原始实验不修改。

官网核对：ICDAR2027摘要2027-02-26、全文2027-03-05（AoE），LNCS最多17页含图表/参考文献，双盲。来源为 https://icdar2027.org/important-dates 与 https://icdar2027.org/call-for-papers ，投稿前需再核对。
