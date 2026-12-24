# modelscope51-personal-agent

**面向低并发模型的事件驱动 Personal Agent 运行时与高频多模态信号处理评测基准（ModelScope AI 公开赛 2027 · 方向五课题 5.1）**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#15-license-与第三方依赖说明)
[![Tests: 158 Passed](https://img.shields.io/badge/pytest-158%20passed-brightgreen.svg)](tests/)

本项目面向个人工作站与端侧设备的低并发推理约束（`concurrency = 1..2`），实现一套**模型无关、无外部数据库服务依赖、可独立 `pip/uv` 安装**的 Python 事件驱动 Personal Agent 运行时（`pa`）及 120 轨迹三模态（`.jsonl` 消息流 + `.png` 屏幕截图 + `.wav` 16kHz 语音）开环评测套件。

---

## 1. 项目解决的核心问题

在单张消费级显卡或个人本地推理环境中（例如单张 24 GB RTX 3090 部署 `Qwen/Qwen3.5-9B`，仅模型 `bfloat16` 权重即占用 `16.80 GiB`，在线解码实占 `21,960 MiB / 24,576 MiB`），推理服务通常只能开放 `1~2` 个并发槽位。当外部语音、屏幕状态变化与群聊通知高频涌入，同时用户通过前台 Chat 提问或实时修改提醒规则时，传统“逐条直推”（`B0`）或“静态固定时间窗合批”（`B2`）面临三项系统性矛盾：

1. **单槽队头阻塞**：后台通知或摘要生成占用唯一槽位时，突发用户提问被迫排队数秒乃至十余秒；若引入全局屏障等待后台更新，连与在途更新毫无关系的普通对话也会被阻塞。
2. **高频冗余与跨模态状态反转**：群聊附和刷屏、静止截图与“先改期/改登机口、后取消或恢复原值”（`A → B → A`）以及跨设备乱序迟到信号，既推高逻辑 Token 消耗，又容易产生过期误报或漏撤。
3. **中断后的业务状态失配**：当后台推理被前台对话打断后，在等待重获槽位期间，原事项可能已被新证据覆盖、取消，或因用户刚修改了免打扰规则而不再允许打扰——盲目续写半截旧草稿会既浪费算力又投递过时信息。

---

## 2. 赛题背景与典型使用场景

围绕魔搭 AI 公开赛 2027 课题 5.1《低并发模型下的事件驱动 Personal Agent 框架与高频信号处理》，本仓库构建并实测了覆盖学习科研、开发运维与日常生活的多模态场景：

- **高频群聊改期与附和风暴（`S1 / S8`）**：数十条“收到 / +1”刷屏中夹杂会议时间或地点的多次变更与回退；
- **研发与服务器告警抢占（`S2 / S6`）**：免打扰专注期间，从终端截图（`.png`）与语音留言（`.wav`）中捕捉 OOM/磁盘告警、CI 构建失败与航班登机口反转（区分“仅 CI 失败提醒，CI 成功静默”）；
- **自然语言实时规则热更新（`S4 / S10`）**：用户通过对话动态下发带语义极性与有效期的免打扰指令，正在排队或被中断的后台任务即时重判路由；
- **跨领域未见场景与五分钟持续开环压测（`S7–S12 / Parametric / Stress`）**：涵盖医院门诊、高铁检票、生鲜取货码更新、家庭传感器渗水告警，以及 `light / near_saturated / overloaded` 三档持续 300 秒的开环压力流。

---

## 3. 与上游参考项目 `Linger`、`PolyStrata` 的能力边界

本项目在设计前系统调研了出题方开源项目 [simplexai-labs/linger](https://github.com/simplexai-labs/linger)（`docs/model-scheduling.md`）与 [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)，明确区分上游已有能力与本项目的增量探索，不将上游机制包装为首创：

| 维度 | 上游 `Linger` / `PolyStrata` 已有能力 | 本项目（`modelscope51-personal-agent`）的能力边界与新增机制 |
|---|---|---|
| **后台让位与并发控制** | `Linger` 已具备后台任务停止信号、确认释放、重新入队、`max(1, hard-1)` 槽位预留与固定 `EventSettle` 合并；`PolyStrata` 具备引擎侧条件式解码时间片调度。 | 作为模型无关的客户端/运行时层，对接任意标准 OpenAI 兼容端点（`vLLM` / `llama.cpp` / `PolyStrata`）；在客户端实现包含 `Prefill` 首字前阶段在内的异步套接字中断（`socket.SHUT_RDWR`）与四阶段抢占时间戳记账，并针对不支持流式取消的通用后端提供短预算降级。 |
| **中断恢复语义** | 传统调度主要关注“释放槽位并重新排队”或底层透明续跑。 | **核心增量——业务状态有效性感知的五动作恢复控制器（`VersionAwareRecoveryController`）**：重获槽位前联合核验 `(matter_rev, policy_rev, deadline)`，动态分流 `RESUME`（有效续写）、`RESTART`（状态已变重算）、`DISCARD`（已取消/过期直接作废）、`REROUTE`（规则变更转入汇总）、`CORRECT`（已发旧版生成更正）。 |
| **唤醒过滤与状态归约** | 规则/时间窗去重合并。 | 引入**独立校准集驱动的保形风险探索唤醒门控**（固定丢弃阈值 $\hat{\tau}_{\alpha}$ 与动态负载延后阈值 $\tau_{\text{defer}}(\hat{\rho}_t)$ 解耦）+ **按事项独立 `event_time_ms` 水位线的版本化状态管理** + **Outbox 投递前二次校验**。 |
| **基线标识约定** | `Linger` 为完整 Go 多通道助理系统。 | 本评测中的 `B2 (custom_window)` 明确定义为**自建固定窗口合批 + 精确去重 + 前台优先基线**，绝不冒充 `Linger` 原生实测。 |

---

## 4. 系统架构图

```mermaid
flowchart TB
    subgraph P["多模态输入与粗细粒度本地感知 (pa.perception)"]
        M1["办公与传感事件流 (.jsonl)"]
        M2["窗口与屏显截图 (.png)\nTier-1 SHA-256 帧哈希 → Tier-2 本地 OCR\n→ Tier-3 低置信度 (<0.82) 2.2x Lanczos ROI 重验"]
        M3["16kHz 语音消息 (.wav)\nRMS VAD 静音门控 → 本地 whisper.cpp"]
        ALIAS["防泄漏不透明别名映射\nev#001 / ref#001 (隔离原始 ID 与文件名)"]
        M1 & M2 & M3 --> ALIAS
    end

    subgraph G["第一层：风险校准轻量唤醒门控 (pa.wake_gate)"]
        WG["8 维领域无关结构与时序图特征 (<1 ms)\n独立校准集 (C1-C6, N=216) 确定固定丢弃线 τ_drop\n实时槽位利用率 ρ_t 驱动延后线 τ_defer(ρ_t)"]
    end

    subgraph S["第二层：版本化事项状态与语义策略管理 (pa.reducer / pa.semantic / pa.policy)"]
        RED["按事项独立 event_time_ms 水位线归约\n支持同批修改/取消/重开、同名实体消歧与超容量自动拆批"]
        POL["自然语言对话策略引擎 (PolicyRule)\n主题 + 语义极性条件 (如仅 CI 失败提醒) + 作用域 + TTL 过期"]
        DEP["按事项依赖关系的前台等待判定\n无关提问 0 ms 直通 · 关联在途提问有界等待最新快照"]
    end

    subgraph R["第三层：低并发抢占网关与业务感知恢复 (pa.model / pa.scheduler)"]
        GW["PriorityModelGateway (concurrency = 1..2)\n显式 BackendCapabilities · 在线耗时估计 · 反饥饿老化保护\n异步 socket.SHUT_RDWR 中断 (覆盖 Prefill 与解码阶段)"]
        REC["VersionAwareRecoveryController\nRESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        GW <--> REC
    end

    subgraph O["第四层：run_id 隔离存储与 Outbox 二次复核 (pa.store)"]
        DB["SQLite (WAL) 单事务提交事项版本与待发 Outbox\n可见投递前复核 (matter_rev, policy_rev) · 幂等键保护"]
    end

    ALIAS --> WG
    WG -- "s < τ_drop (低价值附和/噪声)" --> FOLD["零模型调用折叠或静默归档"]
    WG -- "τ_drop ≤ s < τ_defer(ρ_t)" --> DIG["延后汇总缓冲 (_digest_buffer)"]
    WG -- "s ≥ τ_defer(ρ_t)" --> RED
    CHAT["用户实时 Chat"] --> POL & DEP
    POL --> RED & REC & DB
    RED --> GW
    DEP --> GW
    GW --> LLM["低并发 OpenAI 兼容推理服务\n(Qwen/Qwen3.5-9B · vLLM --max-num-seqs 1..2)"]
    LLM --> DB --> OUT["即时通知 / [更正] 通知 / 到期汇总 / 实时对话回答"]
```

---

## 5. 三项核心技术机制

1. **基于保形方法探索的风险校准唤醒门控（`src/pa/wake_gate.py`）**：
   - 仅使用词法新颖度、时间/数值密度、否定撤回极性、活跃事项重合度等 8 维通用特征，毫秒级计算唤醒分；
   - 基于独立人工标注校准集（`C1–C6`，`216` 条事件，`72` 正例 / `144` 负例）按有限样本阶数 $k_{\max} = \lfloor \alpha(m+1)-1 \rfloor$ 持久化校准产物 `wake_gate_calibration.json`；正例不足（$k_{\max} < 0$，如 $\alpha=0.01$）时自动回退至 $\hat{\tau}=0.0$ 保守全放行；
   - 严格解耦固定丢弃阈值 $\hat{\tau}_{0.03} = 0.73502$ 与负载调制延后阈值 $\tau_{\text{defer}}(\hat{\rho}_t)$，过载期仅将边际信号滑入汇总而不增加永久漏报。
2. **跨模态版本化事项状态与动态语义策略管理（`src/pa/reducer.py`、`src/pa/semantic.py`、`src/pa/policy.py`、`src/pa/store.py`）**：
   - 每条提取操作绑定精确 `source_event_ids`，按事项独立维护 `last_event_time_ms` 防乱序旧事件回滚（例如 `A@150` 不会被同批迟到的 `B@100` 借无关事件 `C@200` 覆盖）；
   - 按批内时间因果序处理 `取消 → 明确重新发布（reopened）` 及同名实体消歧；当微批超过 Guided-JSON 单次容量上限时自动按 3 条切片循环提取；
   - 对话策略解析支持语义极性谓词（如“仅 GitHub CI 失败时通知，CI 成功静默”）与 TTL 到期自动回退，并在 SQLite Outbox 可见投递前二次核验 `(matter_rev, policy_rev)`。
3. **业务状态有效性感知的低并发调度、缓存恢复与按依赖问答（`src/pa/model.py`、`src/pa/scheduler.py`）**：
   - 通过自定义 `_InterruptibleHandler` 捕获底层 TCP 套接字，即使后台请求尚处于长 `Prefill` 首字前阶段也能异步中断并记录四阶段时间戳；
   - 重获槽位前由 `VersionAwareRecoveryController` 校验事项与策略版本，避免对已作废事项执行无谓的 `continue_final_message` 续写；对 Guided-JSON 请求自动回退 `RESTART` 以防破坏 Schema 约束，对多次被抢占未完成请求标记 `incomplete_aborted` 严禁伪装完整输出；
   - 前台 Chat 按实体与作用域依赖图决定是否等待在途批次：无关提问 `0 ms` 零等待直通抢占，关联提问有界等待最新事实落盘。

---

## 6. 当前已实现功能与尚未完成功能

| 类别 | 当前状态 | 说明 |
|---|---|---|
| Python 异步事件运行时、CLI（`pa`）与 `run_id` 隔离 SQLite 存储 | **已实现** | 8 张表全量按 `run_id` 分区，支持 `fresh / resume / persistent` 模式隔离。 |
| 三模态粗细粒度感知（macOS Vision / 跨平台 OCR + ROI 重验 + `whisper.cpp`） | **已实现** | 默认零测试集提示词，记录逐文件感知耗时与调用次数。 |
| 独立校准集保形门控、版本化事项归约、五动作恢复控制器、按依赖问答 | **已实现** | 通过 158 项单测与 10 项审查反例门禁（`scripts/verify_counterexamples.py`）。 |
| Gold Schema v2 分句极性独立评分器与 120 轨迹评测集 | **已实现** | 运行时物理隔离 `gold.json`，支持多事项合并认领、禁用旧值与截止时间核验。 |
| Stage-B `semantic_extract` 入口前的免打扰策略预筛 | **尚未实现（下阶段优化）** | 当前非关注主题若含强时间结构词仍可能先触发一次 Stage-B 提取再进入汇总（详见失败分析）。 |
| 真实操作系统桌面通知守护进程（飞书/邮件 Webhook 实时接入） | **尚未实现（开题后计划）** | 当前通过多模态开环回放集评测，尚未打包常驻系统托盘连接器。 |
| `llama.cpp` / `PolyStrata` 本地端侧引擎实测对比 | **兼容层已实现，真机待补测** | `BackendCapabilities` 已支持 `vllm / polystrata / llama_cpp / generic_openai` 四套能力配置，本次正式真机实验聚焦单卡 RTX 3090 `vLLM`。 |

---

## 7. 快速安装与零密钥离线测试（macOS & Linux 通用）

离线测试使用严格隔离在 `src/pa/mock_backend.py` 中的 `MockLowConcurrencyBackend`（所有记录显式标注 `usage_source="mock_simulated"`，仅用于验证代码逻辑与 CI 回归，**不作为任何性能结论**）：

```bash
# 1. 创建虚拟环境并安装核心包与开发测试依赖
uv venv
uv pip install -e ".[dev]"

# 2. 运行全量 158 项单元测试与防泄漏/反例回归测试
uv run pytest -v
uv run python scripts/verify_counterexamples.py

# 3. 运行独立校准集 (C1-C6, N=216) 唤醒门控阈值校准
uv run pa calibrate --calibration-root benchmarks/calibration

# 4. 运行离线 Mock 模式快速功能冒烟
uv run pa suite --concurrency 1 --backend mock
```

---

## 8. 真实三模态感知演示（区分 macOS 与 Linux 平台边界）

> **重要平台说明**：`scripts/mac_vision_ocr.swift` 调用 macOS 原生 `Vision.framework`，**仅在 macOS 上可用**；干净的 Linux 环境执行 `pip install` 不会包含也无法运行 Apple Vision。Linux 环境请安装跨平台开源 OCR（`rapidocr-onnxruntime` 或 `tesseract`）配合本地编译的 `whisper.cpp`，或直接使用轨迹自带的标准化感知缓存回放运行时调度。

```bash
# [macOS] 编译原生 Vision OCR 辅助工具并配置本地 whisper.cpp
swiftc -O scripts/mac_vision_ocr.swift -o /tmp/mac_vision_ocr
export PA_WHISPER_BIN="$(which whisper-cli)"
export PA_WHISPER_MODEL="/path/to/ggml-small.bin"
uv run pa perceive --trace benchmarks/blind_test/s9_blind_unseen_domains

# [Linux] 安装跨平台 RapidOCR 并配置本地 whisper.cpp（无需 Apple Vision）
uv pip install rapidocr-onnxruntime
export PA_WHISPER_BIN="/path/to/whisper.cpp/build/bin/whisper-cli"
export PA_WHISPER_MODEL="/path/to/ggml-small.bin"
uv run pa perceive --trace benchmarks/blind_test/s9_blind_unseen_domains
```

---

## 9. 真实模型（`Qwen/Qwen3.5-9B` · RTX 3090）复现命令

完整服务端启动参数、SSH 端口映射与 NFS 本地临时盘注意事项详见 [docs/experiments/reproduction.md](docs/experiments/reproduction.md)：

```bash
# 1. 在单张 RTX 3090 (24 GB) GPU 节点启动物理单槽 vLLM 0.26.0 (--max-num-seqs 1)
vllm serve /path/to/Qwen/Qwen3.5-9B \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port 18029 \
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 --language-model-only \
  --enable-prefix-caching --enforce-eager

# 2. 运行 S1-S12 (开发集 + 独立盲测集) 六基线 × 三随机种子交错主实验 (216 轮)
uv run python scripts/run_v2_experiments.py \
  --experiment-id qwen35_9b_c1_main_3rep \
  --traces-root benchmarks/traces benchmarks/blind_test \
  --seeds 51 52 53 --repeats 1 --bootstrap 2000 \
  --backend openai --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 --model qwen3.5-9b \
  --speedup 1.0 --concurrency 1 --alpha 0.03 \
  --ablations --stages --stress

# 3. 运行单槽四模式抢占与业务有效性恢复微基准
uv run pa benchmark-preempt \
  --backend openai --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 --model qwen3.5-9b
```

---

## 10. 数据集体系与公平评测协议

全仓包含 **120 条独立计分轨迹**（`5,609` 条事件、`303` 轮对话、`153` 张 `.png` 截图、`115` 段 `.wav` 语音），按模板族严格隔离为五部分（详见 [docs/experiments/evaluation-protocol.md](docs/experiments/evaluation-protocol.md)）：
- **`benchmarks/traces`（`S1–S6` 开发回归集，6 条）**：保留原始六场景（含 `S5` 五急事零冗余边界反例，`S6` 归入开发回归集不再宣称为盲测）；
- **`benchmarks/calibration`（`C1–C6` 独立校准集，6 条，`216` 事件）**：独立人工布尔标注，专用于校准 $\hat{\tau}_{\alpha}$；
- **`benchmarks/blind_test`（`S7–S12` 独立盲测集，6 条）**：覆盖低频长时序、持续洪峰多轮插问、未见领域（门诊/高铁/生鲜/家庭传感）、在途并发失效、乱序取消重开与同名消歧、关联/无关提问延迟对照；
- **`benchmarks/parametric`（`p001..p096` 参数化配对集，96 条）**：12 个全新服务模板族 × 正反极性 × `ABA/ABC` 配对 × `0%/35%/70%/90%` 四档冗余度；
- **`benchmarks/stress`（持续开环压测集，6 条）**：含 60 秒冒烟及 `light / near_saturated / overloaded` 五分钟（300s）开环流。

**公平性原则**：`B0 (direct)`、`B1 (direct_priority)`、`B2 (custom_window，自建固定窗口)`、`B3 (deterministic_no_crc)`、`C0 (chat_only)` 与 `A (matter)` 共享完全一致的感知文本、初始事项、`900-token` 问答上下文预算（`max_tokens=220`）与到期汇总义务；主指标采用包含全部被中断/重算/续写请求的 **`All Logical Tokens`**，绝不单方面扣除 `A` 的缓存。

---

## 11. 最新真实实验结果（单卡 RTX 3090 · `Qwen/Qwen3.5-9B` · 共 940 轮真机运行）

完整逐场景数据、分账明细与 2,000 次分层配对 Bootstrap 置信区间详见 [docs/experiments/experiment-log.md](docs/experiments/experiment-log.md)（全部数字可由 `artifacts/experiments/qwen35_9b_*` 原始 JSONL 直接重算）：

### 11.1 `S1–S12` 主实验汇总（每配置 216 轮 = 12 轨迹 × 6 基线 × 3 交错随机种子）

| 并发槽位与方法 | 全集逻辑 Token (`S1–S12`) | 全集降幅 (`vs B0`) | 高频洪峰降幅 (`S1+S8`) | `S1–S6` / `S7–S12` 降幅 | 最终关键召回 (`Critical Recall`) | 按时关键召回 (`On-Time`) | 每轨迹误打扰 (`36` 轮总计) | 问答准确率 (`Chat QA`) | 轨迹 Chat TTFT P50 均值 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `c=1` · `B0 (direct)` | `151,467` | `0.00%` | `0.00%` | `0.00% / 0.00%` | `83.33%` | `73.61%` | `1.75` (`63`) | `83.33%` | `8,724.6 ms` |
| `c=1` · `B2 (custom_window)` | `82,872` | `45.29%` | `60.46%` | `57.43% / 36.61%` | `60.97%` | `43.06%` | `0.67` (`24`) | `83.33%` | `1,654.2 ms` |
| **`c=1` · `A (matter)`** | **`58,699`** | **`61.25%`** | **`90.59%`** | **`64.92% / 58.62%`** | **`97.22%`** (`S1–S6` `100%`) | **`77.64%`** | **`0.08` (`3`)** | **`90.91%`** | **`3,505.6 ms` (`-5,219 ms`*)** |
| `c=2` · `B0 (direct)` | `151,505` | `0.00%` | `0.00%` | `0.00% / 0.00%` | `83.33%` | `83.33%` | `1.75` (`63`) | `78.79%` | `3,426.2 ms` |
| `c=2` · `B2 (custom_window)` | `83,154` | `45.11%` | `60.43%` | `57.05% / 36.58%` | `60.97%` | `47.08%` | `0.75` (`27`) | `78.79%` | `401.7 ms` |
| **`c=2` · `A (matter)`** | **`52,784`** | **`65.16%`** | **`91.34%`** | **`69.09% / 62.35%`** | **`98.61%`** (`S1–S6` `100%`) | **`89.31%`** | **`0.17` (`6`)** | **`90.91%` (`+12.1%`*)** | **`3,212.5 ms`** |

### 11.2 参数化冗余度—降幅曲线与五分钟过载压测亮点
- **24 条未见领域配对参数化实验（`72` 轮）**：`A` 整体节省 **`78.50%`** 逻辑 Token（`251,026 → 53,970`，95% CI `[77.21%, 79.64%]`），按输入冗余度 `0% → 35% → 70% → 90%` 分层降幅依次为 **`65.96% → 75.69% → 79.21% → 92.63%`**，清晰标定了跨越 `80%` 降幅门槛的高频冗余区间。
- **五分钟开环过载压测（`overloaded`，300 秒注入 420 事件 + 19 对话，`c=1`）**：`A` 将模型调用从 `436` 次降至 `82` 次（`-81.2%`），误打扰从 `85` 次降至 `15` 次（`-82.4%`），**前台 Chat 首字延迟 P50 从 `B0` 的 `7,725 ms` 降至 `272 ms`（提速 `28.4×`，其中所有无关提问均在 `141~272 ms` 内响应）**。

---

## 12. 消融实验摘要

详见 [docs/experiments/ablation-results.md](docs/experiments/ablation-results.md)：
- **抢占与恢复（232 次真机试验）**：在 `Prefill` 至 `Multi` 全阶段将 `none` 基线 `9,548~13,562 ms` 的前台排队延迟压缩至 `121~299 ms`（最高提速 `100×`）；当在途事项失效时，`version_aware_resume` 较盲目 `prefix_resume` 节省 **`52.5%~71.4%`** 逻辑 Token、缩短单槽后台占用 **`3.6×~24.6×`**。
- **16 变体单变量消融（192 轮真机运行）**：单独关闭事项版本管理（`no_matter_versioning`）令误打扰增加 **`9×`（`1 → 9`）**、Token 上升 `+14.93%`、按时召回下降 `-16.25%`；关闭唤醒门控（`no_wake_gate`）令 Token 上升 `+13.27%`、按时召回下降 `-18.33%`；关闭 Event-Time 水位线（`no_event_time_watermark`）令按时召回下降 `-11.39%`；关闭 Outbox 重判（`no_outbox_recheck`）令误打扰增加 **`5×`（`1 → 5`）**；关闭 2.2× ROI 重验（`no_roi_recheck`）令关键召回从 `97.22%` 跌至 `88.89%`。
- **按依赖等待（`S12`）**：后台紧急更新在途时，无关提问 `0.0 ms` 等待（`c=1` 首字 `210.7 ms`，`c=2` 首字 `153.0 ms`），关联提问精确等待 `1,950~2,404 ms` 获取最新事实。

---

## 13. 失败案例与当前局限性

我们完整保留并分析了所有失分与边界退化案例（详见 [docs/experiments/failure-analysis.md](docs/experiments/failure-analysis.md)）：
1. **混合全集降幅为 `61.25%~65.16%`（未在低冗余混合全集达到 `80%`）**：一方面评测集包含零冗余五急事反例 `S5` 及短流多实体盲测 `S9–S11`；另一方面当前非关注主题若含强日期词仍会先触发一次 Stage-B Guided-JSON 提取再被免打扰策略归入汇总。
2. **单槽前台优先与紧迫通知时限的物理权衡（`S5`）**：`c=1` 下 `A` 的最终关键召回达 `100%`，但因在 `5,883 ms` 主动让位给 `207-token` 的长对话回答，后三条通知迟到（`on_time = 40%`，`c=2` 下恢复至 `80%`）。
3. **混合注意力 `528-token` 缓存页边界**：`Qwen3.5-9B` 在 `vLLM 0.26.0` 中因 Mamba 状态页对齐将 Prefix Cache 块设为 `528 tokens`，短提示词无法命中页级缓存，且实验性 `align` 模式未在流式 `usage` 中回填 `cached_tokens`。
4. **持续五分钟洪峰下的后台饥饿与长汇总截断**：持续高频压测中低优 Stage-B 微批存在 `>10s` 排队饥饿现象；`S7` 累积 12 条延后资讯时受固定 `max_tokens=128` 限制出现尾部条目截断。

---

## 14. 后续 Roadmap

1. **策略前置下沉至 Stage-B 入口**：在进入 `_semantic_buffer` 前先执行当前 `PolicyRule` 路由预判，将免打扰期间的非关注话题零模型调用直入汇总缓冲，消除 `S2/S6/S10` 与持续压测中的冗余 Stage-B 排队；
2. **自适应汇总预算与跨模态无 ID 指代合并**：按待汇总条目数动态缩放 `digest` 生成上限，增强截图 OCR 与语音 ASR 对同一突发故障的跨源实体合并；
3. **端侧 `llama.cpp` / `PolyStrata` 真机横向评测与系统守护进程封装**：补齐 Apple Silicon 本地推理后端对比，并提供可选的本地 Webhook / 桌面通知连接器。

---

## 15. License 与第三方依赖说明

- **许可证**：本仓库源码与合成多模态评测集采用 **MIT License** 开源。
- **核心依赖与可选外部工具**：
  - Python 运行时核心仅依赖标准库（`asyncio`、`sqlite3`、`urllib`）与 `Pillow`（用于局部 ROI Lanczos 裁剪重验），开发测试使用 `pytest`；
  - 可选本地多模态感知工具：macOS 系统原生 `Vision.framework`（通过 `scripts/mac_vision_ocr.swift` 调用）、跨平台 `rapidocr-onnxruntime` / `tesseract`、开源 [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp)；
  - 可选推理服务端：[`vLLM`](https://github.com/vllm-project/vllm)、[`PolyStrata`](https://github.com/simplexai-labs/PolyStrata) 或 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 等任意标准 OpenAI 兼容服务端；
  - 模型权重、个人隐私数据、凭据与本地运行数据库均不纳入版本库。
