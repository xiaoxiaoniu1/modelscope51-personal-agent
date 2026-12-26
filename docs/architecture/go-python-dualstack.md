# Go + Python 双栈架构说明（1.0 / `v1.0.0` Dual-Stack Control/Data Plane + AI Agent Plane）

本文档用直白好懂的语言配合精确到文件的工程边界，说明 `modelscope51-personal-agent` 在 **`1.0`（`v1.0.0`）正式版** 双栈架构中如何把 **Go 后端高并发控制面/数据面（`go-daemon/`）** 与 **Python 多模态感知与 Agent 语义编排面（`src/pa/`）** 解耦协同。

这一分层一方面与出题方 Simplex AI 开源参考项目 **Linger**（Go 常驻守护进程管理事件持久化和推理槽位调度）对齐，另一方面直接体现了清晰的 **Go 后端系统工程 + Python AI Agent 算法编排** 双栈职责边界。

---

## 1. 一句话讲清：Go 和 Python 各自干什么？

可以把整个系统想象成一家“单窗口急诊调度中心”（对应单张 24GB 显卡跑 `Qwen/Qwen3.5-9B`，同一时刻物理并发槽位 `concurrency = 1..2`）：

- **Go 守护进程（`go-daemon/`，6,000+ 行纯 Go 后端控制面与数据面）**：担任 **“急诊分诊台 + 抢占式窗口调度器 + 事务账本数据库”**。
  - 它独占维护 SQLite WAL 数据库连接，保证事项状态更新与通知投递箱（Transactional Outbox）在**同一个数据库事务**里原子落盘，并在真正发出通知前做一次 CAS（乐观版本复验），杜绝过期或已被免打扰拦截的旧消息漏发出去。
  - 它用最小堆（`container/heap`）管理推理槽位排队，支持**最短松弛时间优先（LST）**、**关联问答优先级继承租约（Priority Inheritance Lease）** 和 **防饥饿老化（Aging）**。
  - 当前台用户突然发问时，Go 通过 `context.WithCancel` 毫秒级主动掐断后台正在生成的 HTTP SSE 流（包含 Prefill 阶段），让前台问答立刻拿到显卡槽位；等前台答完、后台任务重新进槽前，Go 先检查业务版本是否已过期/取消/改免打扰，决定执行 **五动作恢复（`RESUME` 前缀续写 / `RESTART` 新状态重算 / `DISCARD` 直接作废 / `REROUTE` 改入晚间汇总 / `CORRECT` 发送更正）**。
- **Python 运行时（`src/pa/`，AI 感知、门控、语义状态机与评测面）**：担任 **“多模态感官 + 风险门控 + 事项状态理解与记忆编排器”**。
  - 负责三层渐进式截图变化检测与 OCR（SHA-256 哈希 -> 文本差分 -> 2.2x ROI 放大复核）、RMS 静音检测与 `whisper.cpp` 语音转写。
  - 负责基于独立人工标注的 **保形风险控制（Conformal Risk Control, CRC）轻量唤醒门控** 与 **策略预路由（Policy Pre-routing）**，把附和闲聊和免打扰普通动态在进大模型前拦截或确定性归并。
  - 负责 Guided-JSON 结构化事项语义提取、同批因果演化状态机（`cancel -> reopen`、同名会议消歧、乱序事件时间防回滚）、确定性结构化头 + 尾动态摘要（Structured Digest），以及完全隔离真值的开环评测器（`evaluator.py`）。

两者之间通过本机 **Unix Domain Socket（`unix:///tmp/pa-*.sock`，零网络栈拷贝）** 或 **Loopback HTTP（`http://127.0.0.1:8090`）** 通信，支持双向 NDJSON 流式交互式进槽校验。

---

## 2. 双栈系统架构图

```mermaid
flowchart TB
    subgraph Inputs["多模态高频输入流 + 用户实时交互"]
        IMG["窗口截图 (.png)"]
        WAV["语音消息 (.wav)"]
        TXT["群聊 / 邮件 / 告警文本"]
        CHAT["前台用户实时提问 & 自然语言改规则"]
    end

    subgraph PyPlane["Python AI 感知与 Agent 语义编排面 (src/pa/)"]
        PERC["多模态感知层 (perception.py)<br/>三层差分 OCR + VAD & whisper.cpp"]
        GATE["CRC 保形风险唤醒门控 (wake_gate.py)<br/>独立校准 tau_drop + 负载调制 tau_defer"]
        PRE["策略预路由 & 规则编译器 (policy.py)<br/>免打扰安全短路 + 语义极性/TTL 编译"]
        SEM["Guided-JSON 事项提取 & 版本状态机<br/>(semantic.py + reducer.py)"]
        MEM["时间点只读记忆视图 & 结构化汇总<br/>(memory.py + scheduler.py)"]
        BRIDGE["跨栈传输桥接层 (go_bridge.py)<br/>Unix Domain Socket / Loopback HTTP + NDJSON"]
    end

    subgraph GoPlane["Go 后端高并发控制面与事务数据面 (go-daemon/)"]
        SRV["HTTP / Unix Socket API 服务<br/>(cmd/pa-daemon + internal/server)"]
        SCHED["单槽抢占式推理网关 (internal/gateway)<br/>LST 最小堆 + 优先级继承租约 + Aging 防饥饿"]
        REC["进槽前新鲜度检查 & 五动作恢复控制器<br/>RESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        SSE["可中断 OpenAI/vLLM SSE 客户端 (backend.go)<br/>context.WithCancel 断连 + Prefix KV Cache 续生"]
        STORE["run_id 隔离 SQLite WAL 事务存储 (internal/store)<br/>writeMu 串行写事务 + CAS Transactional Outbox"]
    end

    subgraph Upstream["底层低并发大模型推理服务"]
        VLLM["vLLM / llama.cpp / OpenAI-Compatible<br/>Qwen/Qwen3.5-9B (concurrency = 1..2)"]
    end

    IMG & WAV & TXT --> PERC --> GATE --> PRE --> SEM
    CHAT --> PRE
    CHAT --> MEM
    SEM & MEM <--> BRIDGE
    BRIDGE <-->|"unix:///tmp/pa-*.sock<br/>JSON + NDJSON"| SRV
    SRV --> SCHED --> REC --> SSE --> VLLM
    SRV --> STORE
    REC <--> STORE
```

---

## 3. 代码目录与“后端工程 vs AI Agent”对照表

### 3.1 Go 后端工程模块（`go-daemon/`）

| 模块路径 | 核心后端知识点 | 具体实现职责 |
| :--- | :--- | :--- |
| `go-daemon/cmd/pa-daemon/main.go` | 守护进程生命周期、优雅停机（Graceful Shutdown） | 支持 `--unix-socket` 与 `--addr` 双监听模式、`PA_DAEMON_READY` 无缓冲就绪握手、`SIGINT/SIGTERM` 10 秒优雅排空关闭 |
| `go-daemon/internal/types/` | 跨语言强类型契约与自定义 JSON 编解码 | 与 Python `schema.py` 字段级对齐的数据契约（`SignalEnvelope`、`MatterState`、`PolicyRule`、`OutboxEntry`、`UsageRecord`、`RecoveryDecision`） |
| `go-daemon/internal/store/` | SQLite WAL 并发读写分离、Transactional Outbox、CAS 乐观锁、幂等去重、多租户/实验 `run_id` 隔离 | 8 张核心表全部按 `run_id` 物理分区；`writeMu` 串行化写事务防止 `SQLITE_BUSY`；`CommitMatterAndOutbox` 同事务写入事项新版本并撤销旧待发通知；`VerifyAndDeliver` 投递前二次核验 `matter_rev` / `policy_rev`；`QueryMemoryAsOf` 时间点一致性快照查询 |
| `go-daemon/internal/policy/` | 确定性规则引擎、TTL 过期自动回退、极性条件过滤 | Go 原生免打扰/主题/状态极性（如“仅 CI 失败提醒，成功静默”）路由判定，供进槽前新鲜度检查和 Outbox 复验直接调用 |
| `go-daemon/internal/gateway/` | `container/heap` 优先级队列、优先级继承（Priority Inheritance）、Aging 防饥饿、HTTP SSE 流式断连抢占 | `waitHeap` 结合前台 Rank、租约提权（`AcquireBoost/ReleaseBoost`）、老化阈值（`max_bg_wait_ms`）与最短松弛时间（LST）；`context.WithCancel` 主动中断 Prefill/Decode 流；支持 `vLLM` `continue_final_message` 前缀续写与五动作恢复状态机；实时对 Prompt 中的原始 `event_id` / 文件路径做 `ev#001` / `ref#001` 脱敏 |
| `go-daemon/internal/server/` | Go 1.22+ 路由多路复用、NDJSON 双向流式回调协议 | 提供 `/v1/runs/{run_id}/*` REST 接口；在 `/generate` 中通过 NDJSON `validate` 帧与 `/gateway/validate` 支持 Python 端自定义恢复校验器在槽位入口实时回调 |

### 3.2 Python AI 感知、Agent 语义与评测模块（`src/pa/`）

| 模块路径 | 核心 AI / Agent 知识点 | 具体实现职责 |
| :--- | :--- | :--- |
| `src/pa/go_bridge.py` | 跨进程 RPC 代理与生命周期托管 | 自动按需编译 `go-daemon/bin/pa-daemon`，封装 `GoDaemonProcess`、`GoDaemonClient`（原生 `AF_UNIX` 与 TCP）、`GoSQLiteStoreProxy` 与 `GoPriorityGatewayProxy`，对上层 `PersonalAgentRuntime` 保持零侵入兼容 |
| `src/pa/perception.py` | 端侧多模态感知与级联降本（Cascade Perception） | Tier-1 SHA-256 精确帧过滤 -> Tier-2 Apple Vision OCR 文本差分 -> Tier-3 2.2x Lanczos ROI 局部放大重识别；RMS 语音静音门控 + `whisper.cpp` 转写及低置信度标记 |
| `src/pa/wake_gate.py` | 保形风险控制（Conformal Risk Control, Angelopoulos et al.） | 基于独立人工标注样本校准固定丢弃阈值 `tau_drop`（正例不足时保守回退 `0.0`），并与负载调制的延后阈值 `tau_defer(rho_t)` 解耦 |
| `src/pa/policy.py` | 自然语言策略编译（NL-to-Policy）与策略预路由 | 将“接下来半小时写代码免打扰，只有 CI 挂了叫我”编译为带 TTL、作用域、例外极性的版本化 `PolicyRule`；安全满足免打扰条件的普通消息在 Stage-B 前直接短路归入汇总 |
| `src/pa/semantic.py` & `src/pa/reducer.py` | Guided-JSON 结构化提取与因果版本化事项状态机 | 严格 JSON Schema 约束提取事项增量（超 3 条自动切片防截断）；按事项独立维护 `event_time_ms` 防止旧消息混批回滚新状态，支持 `cancel -> reopen` 和同名事项时间/地点消歧 |
| `src/pa/memory.py` & `src/pa/scheduler.py` | 依赖感知非阻塞问答、时间点记忆视图、结构化汇总 | 区分“无关问题（直接读 `as_of_ms` 已确认记忆快照秒回）”与“在途关联问题（仅对目标事项触发 Go 网关优先级继承提权）”；汇总采用确定性高优结构化事实头 + LLM 尾动态摘要 |
| `src/pa/evaluator.py` | 零真值泄漏独立开环评测器 | 运行结束后单独加载 `gold.json`，支持合并通知多事项认领、子句级否定/极性判别、投递截止时间（On-Time vs Late）与 `All Logical Tokens` 全链路对称记账 |

---

## 4. 编译、测试与运行命令

### 4.1 编译 Go 守护进程与运行并发竞态检测（`-race`）

```bash
cd go-daemon
go build -o bin/pa-daemon ./cmd/pa-daemon
go vet ./...
go test -race -count=1 ./...
```

### 4.2 运行 Python + Go 跨栈端到端回归测试（434 项全量单测）

```bash
# 仅跑 Go + Python 双栈跨进程（真实 Unix Socket & TCP）契约与抢占恢复测试
uv run pytest -v tests/test_v30_go_python_dualstack.py

# 跑全仓库 434 项单元与回归测试 + 10 项反例门禁
uv run pytest -q
uv run python scripts/verify_counterexamples.py
```

### 4.3 使用 `--runtime-engine go` 运行回放、对比评测与压测

Python CLI 会自动拉起（或通过 `--go-daemon-url` 连接已启动的）Go `pa-daemon`：

```bash
# 1. 离线快速体验 Go 引擎回放与基线对比
uv run pa replay --trace benchmarks/traces/s4_coding_focus_hot_policy --policy matter --runtime-engine go
uv run pa compare --trace benchmarks/traces/s1_lab_meeting_storm --runtime-engine go

# 2. 单独启动常驻 Go 守护进程（连接本地或 SSH 隧道映射的 vLLM Qwen/Qwen3.5-9B）
uv run pa go-daemon \
  --addr 127.0.0.1:8090 \
  --db-path runs/pa_dualstack.sqlite3 \
  --backend openai \
  --base-url http://127.0.0.1:18029/v1 \
  --backend-profile vllm \
  --model "Qwen/Qwen3.5-9B" \
  --concurrency 1

# 3. 通过 Go 守护进程跑真实 Qwen/Qwen3.5-9B 成对评测脚本
uv run python scripts/run_v23_experiments.py \
  --runtime-engine go \
  --backend openai \
  --base-url http://127.0.0.1:18029/v1 \
  --model "Qwen/Qwen3.5-9B" \
  --batch batch1_s1_s12_seed51 \
  --variants B0 A-v23-m3 \
  --perception-mode live \
  --out-dir artifacts/experiments/qwen35_9b_v30_go_dualstack_eval
```

---

## 5. 简历与面试讲法速查（Go 后端 + AI Agent 双栈方向）

- **为什么用 Go + Python 双栈，而不是纯 Python？**
  - Python 生态在端侧多模态感知（Vision OCR / Whisper ASR）、保形统计校准（CRC）、Prompt/Guided-JSON 状态提取和评测分析上开发效率最高；
  - 但在低并发（`concurrency=1..2`）高频事件流下，**连接级流式抢占（`context.WithCancel` 毫秒级掐断 SSE 连接）、多协程优先级堆调度（LST + 优先级继承租约 + Aging 防饥饿）以及 SQLite WAL 单写多读 + Transactional Outbox CAS 原子投递**属于典型的有状态高并发控制面与数据面问题，用 Go 常驻守护进程实现无 GIL 干扰、并发原语清晰且通过 `go test -race` 零竞态验证，架构职责与工业界微服务/Agent Runtime 控制面完全一致。
