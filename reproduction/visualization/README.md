# SwanLab 同页自动科研视图

运行入口：[原 SwanLab 图表页](http://100.88.81.10:5094/charts)。详细结构、数据格式、自动扫描规则和限制见 [服务说明](research_dashboard/README.md)。

代码版本保存在本目录。`/home/gyf/experiment_hub/research_dashboard` 是指向本目录包的符号链接，实际运行使用同一份代码；没有额外修改 SwanLab 安装包。依赖已有 experiment_hub 的 Python 环境、`hub_common.py` 和 `swan_import.py`。

- `research_dashboard/registry.py`：文件发现、最终评估归一化、训练事件适配和比较分组。
- `research_dashboard/charts.py`：官方 SwanLab ECharts API 生成最终指标图表。
- `research_dashboard/service.py`：自动索引、只读查询、错误样本与导出。
- `research_dashboard/native_bridge.py`：在 5094 保留原 UI 并嵌入结果视图的外部代理。
- `systemd/`：当前机器实际使用的三个服务配置，带 CPU/内存限制。
- `tests/`：数据适配/分组测试和直接访问 5094 的浏览器验收。

ECharts 运行资源已下载在 `research_dashboard/static/echarts.min.js`，未提交第三方压缩二进制。恢复资源时使用 README 内固定 URL，并校验 SHA256 后再启动服务。额外 Python 依赖固定在 `requirements-extra.lock`，原有 SwanLab 0.10.3 和 experiment_hub 环境继续使用。
