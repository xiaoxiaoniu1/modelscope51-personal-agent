# modelscope51-personal-agent

**方向五 · 课题 5.1：低并发模型下的事件驱动 Personal Agent 框架与高频信号处理**

不绑死模型、可独立安装运行的事件驱动 Personal Agent 运行框架（Harness）与多模态高频信号回放评测基准。

## 核心目标与阶段任务

1. **Phase 1 · 多模态信号接入与回放评测集**：接入 ≥3 种模态信号（含外部硬件模拟/回放流、本机运行状态/屏幕信号、日常办公通知流），构建覆盖日常低频、突发风暴、重复通知与高优插队的合成/脱敏回放基准，建立“来一条直接调用模型”基线。
2. **Phase 2 · 事件驱动框架与低并发调度层**：面向端侧低并发（`concurrency=1~2`）约束，实现过滤噪音、同类合并、急事插队、非阻塞主对话通道，以及通过 Chat 自然语言实时定制过滤与提醒策略。
3. **Phase 3 · 端到端 Demo 与量化对照报告**：在同等信号流与模型约束下，对比直接推送基线，验证关键提醒延迟、主对话非阻塞响应延迟、误打扰率及 **Token 消耗降低 ≥80%**。

## 参考链接

- [赛事主页 (AIHT2027)](https://modelscope.cn/active/AIHT2027)
- [Linger 开源项目](https://github.com/simplexai-labs/linger) · [Linger 文档](https://heylinger.com/docs)
- [PolyStrata 本地推理引擎](https://github.com/simplexai-labs/PolyStrata)

## 开源与数据约定

- 仅纳入代码、配置模板、合成/脱敏回放集与评测复现脚本（`MIT` 许可证）；
- 任何未脱敏本机截图、录音、真实聊天记录或 API 凭据必须保留在被 `.gitignore` 排除的本地目录中，严禁入库。
