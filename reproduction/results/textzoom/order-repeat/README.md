# 质量顺序与多质量辅助 · 三种子复核

本轮仅新增反向课程与等曝光随机混合各自seed43/44。训练源文件未修改，已有seed42和正式历史不覆盖。启动器在`reproduction/textzoom/order_repeat.py`，从原`order_controls.train`入口执行，最多占用主机GPU1/2，逐次检查空闲并使用全局实验锁。

主结果固定30轮3900步的Last，Best按开发集词准首次最高单列。参考E1/H/S1采用相同42/43/44，双LR只有42，不以带KD的Domain-LK替代。

每张训练图辅助HR/MR/LR各10次；主LR流与同种子S1一致。辅助LR取当轮增强，因此逐图质量次数匹配不等于具体辅助增强实例匹配。保留这一归因限制。

结束时自动生成`comparison.json`、`metrics.csv`、`paired-differences.csv`、`error-cases.jsonl.gz`、逐运行`audit-*.json`和`中文总结报告.md`。页面在SwanLab的当前任务入口，旧页面以`?view=order`访问。

本轮不运行测试集、不增加方法、不开发自适应控制器。三种子共用837张开发图，配对bootstrap同时重采样种子与图像；反复开发选择、场景相关和预训练数据污染仍限制结论。
