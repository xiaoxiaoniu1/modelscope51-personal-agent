# modelscope51-personal-agent

**面向低并发模型的多模态事件调度与增量上下文 Personal Agent 框架（ModelScope AIHT2027 · 课题 5.1）**

面向消费级个人设备与端侧模型的低并发推理约束（`concurrency = 1~2`），构建**模型无关、可独立安装、对大模型友好（LLM-friendly）**的事件驱动 Personal Agent 运行框架（Harness）与多模态高频信号确定性回放评测基准。在群聊刷屏、跨模态状态反转（`10:00 → 09:30 → 10:00`）与乱序信号持续涌入时，实现**零阻塞实时 Chat 对话、发送前过期提醒撤销与 ≥80% 逻辑 Token 降本**。

---

## 核心架构模块

1. **三模态异步接入与确定性回放层（`pa.schema` / `pa.replay`）**
   - 统一抽象携带三段单调时间戳（`event_time` / `ingest_time` / `ready_time`）与原始证据引用的 `SignalEnvelope`，覆盖**外部硬件语音**（`.wav` + `whisper.cpp` 转写）、**运行设备窗口截图与系统状态**（`.png` + OCR/帧差提取）及**办公群聊/日程通知流**（`.jsonl`）；
   - 提供开环按时投递的回放引擎与隔离金标评分器，内置“组会反复改期 + 群聊附和风暴 + Chat 插问与动态改规则”三模态黄金验收轨迹。
2. **事项级增量上下文与版本状态机（`pa.reducer`）**
   - **L1 信号去噪与幂等**：精确拦截重投事件，零 Token 折叠“收到 / +1”附和风暴与静止重复截图帧；
   - **L2 活跃事项状态演进（`MatterReducer`）**：按事项维护修订号 `matter_rev` 与跨源证据链，区分“重复通知”与“`A → B → A` 恢复原值”，拦截乱序晚到的旧截图防回滚，并向模型只投递紧凑增量快照（Delta Context）而非平铺冗长历史。
3. **低并发双通道时限调度与 Outbox 复核（`pa.scheduler` / `pa.store`）**
   - 前台交互（用户 Chat + 临期急事）与后台事件物理分队，统一经过 `ModelGateway` 并发门控（`Semaphore 1~2`，兼容 `llama.cpp` / `PolyStrata` / `vLLM` / `Ollama` 等标准 OpenAI 推理接口）；
   - 单槽下切短后台单批事项数与最大生成长度，在请求边界按剩余时限（Slack）优先放行前台请求；所有可见输出经 SQLite（WAL）Outbox 在发送前复核 `(matter_rev, policy_rev)`，自动撤销未发旧提醒或主动更正已发过期信息。
4. **Chat 自然语言动态规则热更新（`pa.policy`）**
   - 支持用户通过 Chat 自然语言即时修改关注范围、TTL 时限与四级动作路由（`立刻提醒` / `晚点汇总` / `静默记录` / `忽略`），提交新 `policy_rev` 后立即重判队列与 Outbox 中的待发任务。
5. **全链路 Token 账本与成对对照评测（`pa.ledger` / `pa.cli`）**
   - 逐请求记录完整输入、输出、汇总与解析 Token 及首字/完成时延，一键对同一轨迹运行 **`B0`（逐条直推基线）**、**`B2`（固定时间窗合批）** 与 **`A`（事项增量调度完整方案）** 对照实验。

---

## 快速开始（零密钥离线自检 & 真实端点接入）

```bash
# 1. 创建虚拟环境并安装独立 CLI 包 (支持 macOS Apple Silicon 与 Linux)
uv venv && uv pip install -e ".[dev]"

# 2. 一键生成 5 个贴合真实研发日常的三模态场景 (.png 窗口截图 + .wav 普通话语音 + .jsonl 办公消息)
uv run python scripts/generate_daily_benchmarks.py

# 3. 查看真实多模态感知流水线输出 (macOS 原生 Apple Vision OCR + whisper.cpp 语音转写 + 两级帧差/静音门控)
uv run pa perceive --trace benchmarks/traces/s3_internship_interview_dedup

# 4. 一键跑完 S1~S5 全场景 B0 (直推) vs B2 (窗口合批) vs A (事项增量调度) 对照矩阵
uv run pa suite --concurrency 1

# 5. 运行全量单元测试 (含真实 OCR + Whisper 端到端测试)
uv run pytest

# 6. 接入真实本地或远程单槽 OpenAI 兼容端点 (如 RTX 3090 节点上的 vLLM --max-num-seqs 1 / llama-server -np 1 / PolyStrata)
uv run pa suite \
  --concurrency 1 \
  --backend openai \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen3-4b \
  --speedup 1.0 \
  --db-path /tmp/pa-runtime/state.sqlite3
```

> **提示（NFS 环境运行注意）**：若在挂载 NFS 网络盘的 Linux GPU 服务器上运行大规模评测，请通过 `--db-path /tmp/pa-runtime/state.sqlite3` 将运行时 SQLite WAL 状态库指向本地磁盘路径，以避免网络文件系统锁延迟干扰测量。

---

## 目录说明与开源规范

- `docs/proposal/`：[开题与系统架构设计方案](docs/proposal/proposal.md)
- `docs/experiments/`：[实验对照台账](docs/experiments/experiment-log.md) 与量化评测报告
- `src/pa/`：核心事件协议、事项版本状态机、动态策略引擎、低并发调度器、SQLite Outbox 存储与 CLI
- `benchmarks/traces/`：合成/脱敏三模态标准回放轨迹与隔离评分金标
- `tests/`：幂等去重、`A→B→A` 版本恢复、乱序防旧覆盖、动态规则重判与单槽防阻塞单元测试
- **许可证与隐私边界**：全仓代码与合成回放样本采用 `MIT` 许可证；未脱敏个人采集信号、本地运行数据库与密钥配置均由 `.gitignore` 严格隔离。
