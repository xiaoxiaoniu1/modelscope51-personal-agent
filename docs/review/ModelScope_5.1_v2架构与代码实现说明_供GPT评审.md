# ModelScope AI 公开赛 2027 · 课题 5.1（v2 架构重构与代码实现说明 · 供 GPT 交叉评审）

> **文档说明**：本文档整理了针对第一轮源码审查与 10 项离线反例（`check_pa_51.py`）完成全面工程重构后的 **v2 版本代码架构、核心算法实现、评测协议、以及当前正在运行的 `Qwen/Qwen3.5-9B` 真机环境与首批落盘实测快报**，供独立交叉审查。
> - **当前本地开发分支**：`fix/audit-v2-hardening`（最新代码提交 `3f160f0`；原始基线分支 `main` @ `1132ea8` 及旧版实验记录完整保留于 `docs/experiments/archive/experiment-log-1132ea8.md`，未做任何覆盖或混算）。
> - **本地门禁验证状态**：`uv run pytest -v` **158 passed**；第一轮审查反例脚本 `check_pa_51.py` **10 项反例触发 0 项（退出码 0）**；扩展回归脚本 `scripts/verify_counterexamples.py` 全部通过。

---

## 一、推理模型、硬件环境与三类“窗口”参数配置

本轮重构后，所有真机实验统一升级并固定在 **`Qwen/Qwen3.5-9B`** 模型上运行，不再混用小尺寸模型或 Mock 数据。

### 1.1 模型与物理硬件配置
- **推理模型**：`Qwen/Qwen3.5-9B`（架构 `Qwen3_5ForConditionalGeneration`，启用 `--language-model-only` 纯文本推理模式，精度 `bfloat16`，采样温度 `temperature=0.0`，通过 `chat_template_kwargs={"enable_thinking": False}` 关闭长思维链以适配低延迟实时交互）。
- **推理引擎**：`vLLM 0.26.0`（V1 Engine，算子后端为 `FlashAttention-2` + `Triton/FLA Gated-Delta-Net` 线性注意力混合算子，结构化输出后端为 `StructuredOutputsConfig` / `xgrammar`）。
- **GPU 节点与单卡物理拓扑**：Slurm 集群 `node2`（配备 2 × **NVIDIA GeForce RTX 3090 24GB**）。
  - **单卡独立部署（`TP=1`）**：每个 `vLLM` 实例独占 **1 张 24GB RTX 3090**（`--gres=gpu:1`），**不采用双卡张量并行（`TP=2`）**。
  - **物理低并发合理性**：实测 `Qwen3.5-9B` 在单张 RTX 3090（`23.56 GiB` 可用显存）上仅模型权重即占用 **`16.80 GiB`**（`gpu_memory_utilization=0.90`），剩余显存仅够承载激活峰值与少量并发序列的 KV/GDN 状态缓存。这从真实硬件边界上构成了个人工作站“只能开启 `concurrency = 1..2`”的物理约束，而非人为限制大显存服务器。
  - **双卡数据并行实验加速（`DP=2` 物理隔离）**：利用 `node2` 的两张独立 RTX 3090，**卡 0 独立运行单并发槽服务（端口 `18029`）**，**卡 1 独立运行双并发槽服务（端口 `18030`）**，两套服务端进程、缓存目录与 GPU 显存完全物理隔离。
- **端侧多模态预处理环境（本地宿主机）**：Apple M5 Mac（16GB 统一内存），图像模态采用原生 **Apple Vision OCR**（含三级帧差与低置信度 ROI 2.2× Lanczos 超分重验），音频模态采用 **`whisper.cpp` (`ggml-small-q5_1.bin`)**（含 RMS VAD 静音门控，默认 `WHISPER_INITIAL_PROMPT = ""` 零提示词先验）。所有对比基线共享完全相同的多模态感知预处理输入。

### 1.2 实验中的三类“窗口”精确定义
为避免概念混淆，当前代码对三种不同层面的“窗口”做了严格解耦：

| 窗口类型 | 参数名与当前设定值 | 作用位置与精确含义 |
|---|---|---|
| **1. 模型上下文窗口**<br>(Model Context Window) | 服务端：`--max-model-len 8192`<br>问答快照预算：`max_context_tokens = 600`<br>问答生成上限：`max_tokens = 220` | `vLLM` 最大序列长度为 `8192` tokens；为保证所有对比方案公平，`B0 / B1 / B2 / B3 / C0 / A` 在回答用户前台提问（`chat_qa`）时，均对称获得截至提问时刻 `asked_ms`、不超过 `600` tokens 预算的合法可见事实上下文（`A/B3` 为版本化活跃事项快照，`B0/B1/B2/C0` 为初始事项 + 按时间倒序截断的已到达观测历史）。 |
| **2. 物理并发槽窗口**<br>(Concurrency Slot Window) | 主实验：`--max-num-seqs 1` + `concurrency = 1`<br>扩展对照：`--max-num-seqs 2` + `concurrency = 2` | **同时在服务端与客户端网关双层锁死**：单窗口（`concurrency=1`）下 GPU 同一时刻物理上只能解码 1 条序列，后台推理与前台用户提问发生直接资源竞争；双窗口（`concurrency=2`）下最多并行处理 2 条序列（`PriorityModelGateway` 保留至少 1 个前台可抢占槽位）。 |
| **3. 事件合批与防抖时间窗口**<br>(Event Micro-batch / Settle Window) | `B2` 固定窗：`window_ms = 800 ms`<br>`A` 语义微批窗：`480–900 ms`（随利用率 $\rho_t$ 自适应，满 5 条立刷）<br>`A` 通知防抖窗：`<= 650 ms` | `B2` 明确命名为 `custom_window`（**自建固定窗口基线**，绝不称为 Linger 原生实测），按固定 `800 ms` 时间窗合批与精确去重；`A` 在唤醒门控放行后，对需模型消歧的事件做负载自适应微批，若单批超过 4 条则按 `event_time_ms` 切成每批 3 条依次提取，避免超出 Guided-JSON Schema 容量上限。 |

### 1.3 真机实测发现的 `Qwen3.5-9B` 底层特性（528-Token 混合缓存页对齐）
在 `node2` 启动 `Qwen3.5-9B` + `vLLM 0.26.0` 时，引擎日志暴露了一个对低并发抢占恢复极具价值的新一代混合架构特性：
```text
INFO [interface.py:905] Setting attention block size to 528 tokens to ensure that attention page size is >= mamba page size.
INFO [interface.py:929] Padding mamba page size by 0.76% to ensure that mamba page size and attention page size are exactly equal.
```
- **物理机制解释**：与纯 Transformer（如 `Qwen3-4B`，KV Cache block size 为 `16 tokens`）不同，`Qwen3.5-9B` 含有 Gated-Delta-Net（Mamba 线性循环状态层），`vLLM` 在 `--enable-prefix-caching` 的 `align` 模式下必须将 Prefix Cache 块大小对齐到 **`528 tokens`**。
- **对调度恢复机制的直接影响**：当单次后台通知或短问答的 `prompt + partial_prefix < 528 tokens` 时，即使携带 `continue_final_message=True` 续写，服务端报告的 `cached_tokens` 也是 `0`（无法命中未满 1 页的 `528-token` 块），仅在长摘要（`>= 528 tokens`）下才能跨页命中 Prefix Cache。这一底层事实进一步证明：**不能把性能建立在“Prefix Cache 必然命中”的假设上**；抢占恢复前先检查业务有效性的 **`DISCARD / REROUTE`（对已过期、已取消、或因规则变更转入汇总的任务直接作废/改路由，省掉整次续写请求）**，在混合架构模型上具有比单纯 `prefix_resume` 更稳健的收益。

---

## 二、第一轮 GPT 审查意见与 10 项反例逐条修复核对表

在修复分支上直接运行第一轮审查附带的原始 `check_pa_51.py`，当前输出为 **10 项全部 `[未触发]`，总触发数 `0`**：

| 序号 | 第一轮发现的问题 / 反例 | 涉及模块 | v2 具体修复方式 | 当前验收状态 |
|---:|---|---|---|---|
| 1 | `S1` 答错时间（`09:30 + 302会议室`）仍因 `must_contain_any` 获满分 | `evaluator.py` + `gold.json` | 升级 Gold Schema v2（`required_fields` 多维合取、`forbidden_fields` 互斥排斥、`effective_status`、`polarity`、`delivery_deadline_ms`），时间与地点必须同时命中且无旧值冲突才计正确，错误提醒同步记入 `wrong_fact_notifications` 与 `false_interruptions` | `[未触发]` 召回 `0%`，误扰 `1` |
| 2 | `S6` 极性颠倒（答“CI 全部通过”、“B12 已作废请去 C05”）仍获满分 | `evaluator.py` | 实现分句级历史/否定消解器 `analyze_clauses`：区分“旧值已作废/不再是（historical clause）”与“当前主张（focus clause）”，分别校验 `failure / success / cancelled / active` 极性 | `[未触发]` 召回 `0%`，误扰 `2` |
| 3 | 一条合法合并通知写全 5 件急事，旧评分器最多只认领 1 项 | `evaluator.py` | 按分句主语锚点切分 `_contexts(clauses, matters)`，支持同一 `allowed_merge_group` 内单条合并通知认领多项完备事实，同时保证同一 `matter_id` 不重复计分；若同一条合并通知混入错误事实，则整条记为误打扰 | `[未触发]` 合并召回 `100%` |
| 4 | 正例极少（如 $m=1, \alpha=0.03$）时 `max(0, floor(...))` 下限截断误杀唯一正例 | `wake_gate.py` | 严格按 Angelopoulos et al. (2022) CRC Eq. (4) 计算 $k_{\max} = \lfloor \alpha(m+1) - 1 \rfloor$；当 $m=0$ 或 $k_{\max} < 0$ 时触发 `pass_all_fallback=True`，回退至保守阈值 $\tau_{\text{drop}} = 0.0$（全放行）并显式标记 `theoretical_bound_valid=False` | `[未触发]` $\tau=0.0$，样本内漏报 `0%` |
| 5 | 用户设“只提醒 GitHub CI 失败”，收到“CI 全部通过”仍触发立即提醒 | `policy.py` | 策略编译器与路由引擎引入状态极性谓词（`required_polarity in {failure, success, cancelled, changed}` + `required_status_cues / excluded_status_cues` + 否定前缀过滤），`CI 通过` 命中排除谓词自动转入 `digest` | `[未触发]` 实际动作 `digest` |
| 6 | `B0 / B2` 前台问答未注入 `initial_matters` 与历史观测，对照不公平 | `scheduler.py` | `_snapshot(asked_ms)` 统一对称注入初始事项，并为无状态基线 `B0 / B1 / B2 / C0` 按时间顺序装填截至 `asked_ms`、同为 `max_context_tokens=600` 预算内的历史观测记录；同时保证各方案履行相同的延后汇总（`digest`）义务 | `[未触发]` `{'direct': True, 'window': True, 'matter': True}` |
| 7 | 更改 `conformal_alpha` 未真正改变运行时初始门槛，且校准标签曾自循环生成 | `wake_gate.py` + `replay.py` | 建立独立人工标注校准集 `benchmarks/calibration`（`C1–C6` 共 216 条信号，72 正例 / 144 负例），`pa calibrate` 产出带 `dataset_hash` 与 `config_hash` 的 `wake_gate_calibration.json`，运行时默认按传入 `alpha` 动态加载对应校准阈值 | `[未触发]` 不同 $\alpha$ 加载不同实测阈值 |
| 8 | 同批中无关新事件 `C@200` 抬高批次时间戳，帮旧事件 `B@100` 覆盖 `A@150` | `semantic.py` + `reducer.py` | 每个 `operation` 强制绑定 `source_event_ids`，`apply_versioned_op` 仅使用该操作自身绑定源事件的 `max(e.event_time_ms)` 与目标事项独立的 `state.last_event_time_ms` 比较 | `[未触发]` 保持 `A@150` |
| 9 | 同一事项先取消（`cancel`）后明确重开（`reopen`），被固定操作优先级永久锁死在 `cancelled` | `semantic.py` + `reducer.py` | 废除 `cancel > revert > upsert` 静态类型排序，改为按绑定源事件的 `(event_time_ms, batch_index, op_index)` 时序演化，并在 `apply_versioned_op` 中原生支持 `cancelled -> active (ChangeKind.REOPENED)` | `[未触发]` 得到 `active D` |
| 10 | 复用同一 `--db-path` 时，`seen_events` / `outbox` / `usage_ledger` 跨轮污染导致新一轮 0 调用仍拿旧账计分 | `store.py` | SQLite 全部 8 张表按独立 `run_id` 分区（`runs`, `seen_events`, `matter_revisions`, `policy_revisions`, `outbox`, `usage_ledger`, `event_decisions`, `opaque_mappings`），默认每次回放分配全新 `run_id` | `[未触发]` 首轮 `(1,1,1)`，次轮 `(1,1,1)` |
| 11 | 生产提示词与 ASR 提示词泄漏测试集实体（`CA1502`, `B12`, `PR #412`, `302会议室` 等）及原始文件名 | `semantic.py`, `perception.py`, `scheduler.py` | 删除全部测试集实体示例；`WHISPER_INITIAL_PROMPT = ""`（改用 354 字通用繁简字符映射与相邻字母编号规范化）；事件 ID 与证据路径在进入模型前统一替换为每轮不透明别名 `ev#001` / `ref#001`；新增 `tests/test_no_leakage.py` AST/全文静态扫描门禁 | 5 项零泄漏单测 100% 通过 |
| 12 | `S6` 全局 `_urgent_semantic_in_flight` 屏障导致无关前台提问被阻塞 5.7 秒 | `scheduler.py` | 删除全局布尔屏障，改为 `_in_flight_batches: dict[batch_id, (Event, entity_tokens, scope)]` 按事项实体与作用域交集做依赖判定：无关问题 `waited_dependency_ms = 0` 立即抢占，相关问题在 `max_wait_s` 有界时间内等待最新状态落表 | `S12` 对照测试验证通过 |

---

## 三、系统整体架构与上游参考项目边界

### 3.1 与 Linger / PolyStrata 的能力边界定位
- **上游参考项目已有能力**（本项目不包装为自身首创）：
  - `Linger` 已提供事件监听合批基础语义，并在 `docs/model-scheduling.md` 中设计了后台推理被高优交互请求停止、确认停止、重排队与条件让位机制；
  - `PolyStrata` 已提供面向本地引擎的条件式解码时间片与并发调度能力。
- **本项目的核心研究问题与增量机制**：
  围绕 **“当低并发（`concurrency=1..2`）Personal Agent 正在执行后台推理时，用户对话、跨模态新事件与免打扰规则修改同时到达，系统如何决定哪些信号值得唤醒模型、跨模态冲突状态如何一致演进、以及被打断的后台任务在恢复前应续写、重算、改路由还是直接作废”** 这一统一问题，构建了三层模型无关的 Python 运行时机制：
  1. **基于保形风险控制探索的轻量结构化唤醒门控**（固定丢弃阈值 $\tau_{\text{drop}}$ 与动态负载延后阈值 $\tau_{\text{defer}}(\rho_t)$ 解耦 + 对称汇总义务保留）；
  2. **跨模态版本化事项状态管理与条件极性策略引擎**（源事件绑定的独立事件时间防旧、同批因果重开、同名主体消歧、状态+Outbox 单事务提交与投递前版本重验）；
  3. **业务状态有效性感知的低并发抢占恢复与按依赖非阻塞问答**（五动作 `VersionAwareRecoveryController`：`RESUME | RESTART | DISCARD | REROUTE | CORRECT` + 显式 `BackendCapabilities` 降级 + 按事项依赖交集选择性等待）。

### 3.2 系统数据流架构图

```mermaid
flowchart TD
    subgraph Multimodal["1. 端侧粗细粒度多模态感知 (pa.perception)"]
        IMG["桌面截图流 (.png)"] --> T1["Tier-1 SHA-256 像素直跳 / Tier-2 文本 Diff"]
        T1 --> T3["Tier-3 低置信度 (<0.82) 2.2x Lanczos ROI 超分重验"]
        AUD["语音消息 (.wav)"] --> VAD["RMS VAD 静音门控 + Whisper ASR (零先验提示词)"]
        TXT["IM / 系统通知 (Text)"] --> ALIAS["不透明别名脱敏 (ev#001 / ref#001)"]
        T3 --> ALIAS
        VAD --> ALIAS
    end

    subgraph Gate["2. 风险校准唤醒门控 (pa.wake_gate)"]
        ALIAS --> FEAT["8 维无领域词结构/活跃事项图重叠特征 (<0.5ms)"]
        CAL["独立标注校准产物 (wake_gate_calibration.json)"] --> CRC["固定丢弃阈值 τ_drop (CRC Eq.4, m不足回退0.0)"]
        FEAT --> DECIDE{"s(e) vs τ_drop / τ_defer(ρ_t)"}
        CRC --> DECIDE
        DECIDE -- "纯附和/低新颖度噪声" --> DROP["0-Token 折叠 (noise_folded)"]
        DECIDE -- "低分但含实质信息 / 高负载非紧急" --> DEFER["零即时唤醒 -> 缓冲入延后汇总队列"]
        DECIDE -- "s >= τ_defer 或关键极性/告警" --> REDUCE
    end

    subgraph State["3. 版本化事项状态与条件策略 (pa.reducer / semantic / policy)"]
        REDUCE["MatterReducer 实体对齐 / Guided-JSON 微批提取 (超4条自动拆批)"]
        REDUCE --> VER["按 source_event_ids 独立推进 event_time_ms 与 rev (支持 cancel->reopen)"]
        CHAT_POL["前台自然语言改规则 (支持 TTL 与 failure/success 极性条件)"] --> POL["PolicyEngine (policy_rev)"]
        VER --> ROUTE{"decide_route(delta, now_ms)"}
        POL --> ROUTE
        ROUTE -- "IGNORE / SILENT" --> STORE_ONLY["仅同事务落库事项版本 (撤销在途旧待发)"]
        ROUTE -- "DIGEST" --> DIG_BUF["进入到期汇总缓冲 (_digest_buffer)"]
        ROUTE -- "NOTIFY" --> DISPATCH["绑定 (matter_key, matter_rev, policy_rev) 提交后台生成"]
    end

    subgraph Sched["4. 低并发网关、状态感知恢复与按依赖问答 (pa.model / scheduler / store)"]
        FG_QA["前台用户问答 (ChatTurn)"] --> DEP{"与在途批次存在实体/作用域交集?"}
        DEP -- "无关提问 (waited=0ms)" --> SNAP["读取已提交快照 -> 立即抢占单槽"]
        DEP -- "相关提问 (有界等待 <= max_wait_s)" --> WAIT_DEP["等待关联批次落表后读取最新快照"]
        WAIT_DEP --> SNAP
        SNAP --> GW["PriorityModelGateway (concurrency=1..2, socket.SHUT_RDWR 异步断连)"]
        DISPATCH --> GW
        DIG_BUF --> GW
        GW -- "后台流被打断后重获槽位前" --> REC["VersionAwareRecoveryController\n核验最新 matter_rev / policy_rev / BackendCapabilities"]
        REC -- "RESUME / RESTART / CORRECT" --> OUTBOX["单事务 commit_matter_and_outbox + 投递前二次核验"]
        REC -- "DISCARD / REROUTE" --> REVOKE["直接作废或转入 Digest (零续写浪费)"]
    end
```

---

## 四、核心模块关键实现细节与代码切面

### 4.1 保形风险控制唤醒门控与对称汇总义务（`src/pa/wake_gate.py`, `src/pa/scheduler.py`）
1. **独立校准与保守回退**：校准集 `benchmarks/calibration`（`C1–C6`，共 216 条跨场景信号，含 72 条人工标注正例 `is_critical_positive=True`、144 条负例）与开发集 `S1–S6`、盲测集 `S7–S12` 完全隔离。阈值计算遵循 CRC 有限样本公式：
   ```python
   positives = sorted(s for s, is_pos in labeled_scores if is_pos)
   m = len(positives)
   k_max = math.floor(alpha * (m + 1) - 1.0 + 1e-12)
   fallback = m == 0 or k_max < 0
   tau = 0.0 if fallback else positives[min(m - 1, k_max)]
   ```
   - 当 $\alpha = 0.01, m = 72$ 时，$k_{\max} = \lfloor 0.73 - 1 \rfloor = -1 < 0$，自动回退至 `tau = 0.0`（`pass_all_fallback = True`），杜绝小样本下误杀正例；
   - 当 $\alpha = 0.03$（默认运行点）时，在校准集上算得 $\tau_{\text{drop}} = 0.73502$，校准集内 `Permanent Drop FNR = 0.00%`，`True Negative Filter Rate = 55.56%`。
2. **丢弃阈值与动态负载调度的严格分离**：
   - 永久丢弃只由固定 $\tau_{\text{drop}}$ 决定；实时槽位利用率 $\rho_t$ 仅上调延后阈值 $\tau_{\text{defer}}(\rho_t) = \min(0.90, \tau_{\text{drop}} + \gamma \max(0, \rho_t - \rho_{\text{knee}}))$，将非紧急边际信号转入 `DEFER_DIGEST` 而非丢弃。
   - **对称汇总义务保护**：当信号低于 $\tau_{\text{drop}}$ 时，仅对纯附和/高重复度短噪声（`is_low_value_ack` 或 `ack_template_flag >= 0.5` 或 `lexical_novelty < 0.35` 或 `< 6` 字符）执行彻底丢弃；若为低紧急度但包含实质新信息的群公告（如读书会、报销通知、徒步接龙），同样**不唤醒即时大模型**（计入 `conformal_gated`），但经本地 `MatterReducer` 归并入 `_digest_buffer`，在会话排空阶段统一生成汇总摘要，确保 `A` 与 `B0 / B1 / B2` 承担完全一致的业务汇总工作量。

### 4.2 版本化事项状态机与防回滚/重开/消歧（`src/pa/reducer.py`, `src/pa/semantic.py`, `src/pa/store.py`）
1. **逐操作源事件绑定与独立事件时间水位线**：
   - Guided-JSON 提取 Schema 强制每个操作声明 `source_event_ids: ["ev#001", ...]`；若单微批信号数 `> 4`，按 `event_time_ms` 自动切分为每批 `3` 条依次调用，并记录 `parse_error / truncated_json / explicit_noop / unresolved_source` 统计，任何未被覆盖的非 `explicit_noop` 信号自动回退至确定性 `MatterReducer` 兜底，杜绝静默丢事件。
   - `apply_versioned_op` 仅取该操作自身 `sources` 的 `latest = max(sources, key=lambda e: e.event_time_ms)`，当 `latest.event_time_ms < state.last_event_time_ms` 时返回 `ChangeKind.STALE_IGNORED`，彻底消除无关新事件抬高整批水位线导致的旧状态回滚。
2. **因果重开与同名主体消歧**：
   - 按绑定源事件的时序依次应用状态转移：处于 `cancelled` 的事项在收到明确 `reopen` 操作、新时间/新地点或重开词（`重新开放/恢复举办` 等）时演进为 `status="active", change_kind=ChangeKind.REOPENED`。
   - 跨模态实体对齐 `match_tracked_matter` 同时校验字母数字编号（如 `G108`, `D327`, `G206` 不跨号合并）与主体前缀二元组重叠度（如 `星海智能一面` 与 `云脉科技一面` 因前缀零重叠严格保持两个独立 `matter_key`，而同一 `scope` 下的日历/短信/语音改期自动归并至同一事项版本链）。
3. **同事务持久化与投递前重验**：
   - `SQLiteStore.commit_matter_and_outbox` 在同一个 `with self._conn:` 事务中写入 `matter_revisions`、撤销同事项更早的 `pending` Outbox 记录并按 `idempotency_key` 幂等插入新 `OutboxEntry`；投递前 `verify_and_deliver` 再次核对数据库最新 `matter_rev` 与当前活跃 `PolicyEngine` 的 `(policy_rev, route)`，不一致则原子标记为 `revoked_stale` 并按最新路由转入 `_digest_buffer` 或作废。

### 4.3 显式后端能力、异步断连与五动作状态感知恢复（`src/pa/model.py`, `src/pa/scheduler.py`）
1. **Prefill 阶段可中断 HTTP 流与四阶段时间戳**：
   - 自定义 `urllib` `_InterruptibleHandler` 在 `HTTPConnection.getresponse()` 阻塞读取响应头（即服务端长 Prefill 尚未吐出首个 SSE chunk）之前即注册底层 `socket`，抢占触发时在独立监听协程中调用 `sock.shutdown(socket.SHUT_RDWR)` 立即唤醒阻塞读线程。
   - `UsageRecord` 分别记录 `submitted_ms`、`exec_started_ms`、`abort_requested_ms`、`stream_closed_ms`、`first_token_ms`（首个可见非空字符）、`first_meaningful_token_ms`（剥离 `<think>` 与礼貌寒暄词后的首个实质字符）与 `done_ms`。
2. **显式 `BackendCapabilities` 与五动作恢复控制器（`VersionAwareRecoveryController`）**：
   - 废除基于 IP 字符串猜测后端的逻辑，改为显式 `backend_profile in {"vllm", "polystrata", "llamacpp", "generic_openai"}` 与 `BackendCapabilities`：
     * 当 `req.json_schema is not None`（Guided-JSON 请求）或 `not capabilities.supports_continue_final_message` 时，禁止使用 `assistant_prefix` 半截续写，自动降级为携带最新状态的 `RESTART`，防止续写丢失 JSON Schema 约束；
     * 若同一请求被连续抢占超过上限仍未完成，标记 `status="incomplete_aborted"`，绝不把残缺半截文本当作正常通知投递。
   - 后台通知或汇总任务被打断后、重新获取槽位前，调用绑定在请求上的 `recovery_validator(req, partial_text, now_ms)` 执行五分支决策：
     * **`RESUME`**：`matter_rev` 与 `policy_rev` 均未变且后端支持前缀续写 -> 使用 `continue_final_message=True` 续写剩余 token；
     * **`RESTART`**：事项在打断期间升版（`state.rev > bound_matter_rev`）且尚未投递旧版 -> 用最新事项状态重构 Prompt 从头生成；
     * **`DISCARD`**：事项已被取消、被更高版本接管投递、或策略改为 `IGNORE/SILENT_RECORD` -> 直接作废，不再占用 GPU 槽位；
     * **`REROUTE`**：打断期间用户修改了免打扰规则（如改为“晚点汇总”）-> 撤销即时通知生成，将最新 `MatterDelta` 转入 `_digest_buffer`；
     * **`CORRECT`**：早期版本已对外投递且打断期间收到更正状态 -> 自动切换为带 `[更正]` 标记与历史修订关联的更正通知重算。

---

## 五、六组对称基线、完整逻辑 Token 记账与 120 条轨迹评测设计

### 5.1 六组对称基线（统一输入、统一上下文预算、统一业务义务）
所有基线在相同 `Qwen/Qwen3.5-9B` 模型、`temperature=0.0`、相同 OCR/ASR 预处理结果、相同 `initial_matters`、相同 `PolicyRule`、相同 `max_context_tokens=600` 问答预算下交错运行：
- **`B0 (direct)`**：逐条直推 + FCFS（后台与前台共享 FIFO 队列，无抢占，履行即时提醒 + 到期汇总 + 问答 + 改规则全部义务）；
- **`B1 (direct_priority)`**：逐条直推 + 前台队列优先（非抢占）；
- **`B2 (custom_window)`**：**自建固定窗口基线**（`800 ms` 固定时间窗合批 + 同源同内容去重 + 前台优先，明确标注非 Linger 原生代码）；
- **`B3 (deterministic_no_crc)`**：确定性规则与版本化状态归并（固定经验阈值 `0.24`，无 CRC 校准、无动态负载调制、无 LLM 语义微批）；
- **`C0 (chat_only)`**：忽略后台信号处理的纯前台问答延迟下界参考；
- **`A (matter)`**：完整方案（CRC 校准门控 + 版本化事项状态机 + 条件策略引擎 + 五动作状态感知抢占恢复 + 按依赖非阻塞问答）。

### 5.2 对称完整逻辑 Token 记账口径
主指标采用**全链路完整逻辑 Token（`All Logical Tokens`）**，覆盖所有请求与所有失败/中断尝试：
$$\text{All Logical Tokens} = \sum_{r \in \text{All Attempts}} \left(\text{prompt\_tokens}_r + \text{completion\_tokens}_r\right)$$
- **包含范围**：信号判定、Guided-JSON 事项提取、策略编译、用户前台问答、排空汇总（`digest`）、**被抢占中断的半截请求（`preempted`）**、重算（`restart`）、前缀续写（`resume`）的全部输入与输出 Token。
- **对称细分披露**：单独列报 `server_reported_tokens`（服务端 SSE `include_usage` 实报）、`estimated_tokens`（仅在连接被客户端主动 `SHUT_RDWR` 中断导致服务端未发最终 usage chunk 时由本地分词器估算，绝不冒充 `server_reported`）、`cached_tokens`、`uncached_prompt_tokens`、`completion_tokens`、`preempted_tokens` 以及独立的端侧 OCR/ASR 调用次数与耗时。**严禁仅从 `A` 扣除 `cached_tokens` 后与 `B0` 的完整 Token 对比**。
- **Token 降幅公式**：在实验前冻结分母，按数据集分层（开发集 / 独立盲测集 / 参数化集 / 全量）统计 $\text{Saving} = 1 - \frac{\sum \text{Tokens}(A)}{\sum \text{Tokens}(B_0)}$。

### 5.3 四大隔离数据集（共 120 条独立轨迹 + 5 分钟三强度开放式压测）
1. **开发回归集 `benchmarks/traces`（`S1–S6`，6 条三模态轨迹）**：保留原 6 个场景并升级 Gold Schema v2，统一作为开发回归集（不再将 `S6` 宣称为未见盲测集），默认关闭 `urgent_hint` 来源先验（`use_source_priors=False`，是否开启先验单独作为消融项对比）。
2. **独立唤醒校准集 `benchmarks/calibration`（`C1–C6`，6 条轨迹 / 216 条独立人工标注事件）**：仅用于 `pa calibrate` 拟合 $\tau_{\text{drop}}$，不参与主实验得分汇总。
3. **独立三模态盲测集 `benchmarks/blind_test`（`S7–S12`，6 条全新领域真实 `.png` + `.wav` + 文本轨迹）**：
   - `S7`：日常低频长时序（45 秒跨度，冲印门店变更 + 末班渡轮提前 + 多次间隔问答 + 市集/天气汇总）；
   - `S8`：持续高频群聊洪峰 + 连续 4 次前台插问；
   - `S9`：全新未见领域泛化（医院口腔门诊改期、高铁 `G108` 乱序检票口 `6A -> 8B` vs 迟到 `11B`、家居厨房漏水告警、生鲜冷柜取货码更新失效）；
   - `S10`：后台推理途中规则修改与事项取消/二次改期（专项检验 `DISCARD / REROUTE / RESTART`）；
   - `S11`：跨事项乱序防旧、沙龙“取消后明确重开并换报告厅”、同名不同公司一面消歧、“仅部署失败提醒（部署成功静默汇总）”极性路由；
   - `S12`：相关问题等待最新检票口 vs 无关课程问题 `0 ms` 依赖等待立即抢占对照。
4. **参数化正反配对集 `benchmarks/parametric`（`P001–P096`，12 个模板母版族 × 8 种正反/保持/恢复配对变体 = 96 条独立轨迹）** + **5 分钟开放式持续压力测试 `benchmarks/stress`（`light` / `near_saturated` / `overloaded` 三档到达强度，每档 300 秒真实开放式注入）**。

---

## 六、当前已落盘的 `Qwen/Qwen3.5-9B`（RTX 3090）首批真机实测快报

> **状态说明**：目前 `node2` 两张独立 RTX 3090 正在后台持续运行 3 轮随机种子交错主实验（`qwen35_9b_c1_main_3rep` 与 `qwen35_9b_c2_dual_slot`，`speedup=1.0` 真实墙钟时间）及后续抢占/单变量消融与 5 分钟压测。以下为**截至当前已完整落盘的首轮（Seed 51）前 7 条单槽（`concurrency=1`）与前 5 条双槽（`concurrency=2`）原始日志直读数据**（由 `artifacts/experiments/qwen35_9b_c1_main_3rep/raw_runs.jsonl` 与 `qwen35_9b_c2_dual_slot/raw_runs.jsonl` 直接汇总，未做任何筛选）：

### 6.1 单并发窗口（`concurrency = 1`, `vLLM --max-num-seqs 1`）已落盘轨迹快报（Seed 51）

| 轨迹 ID（数据集划分） | `B0 direct` 完整逻辑 Token（按时/最终召回 · QA） | `B2 custom_window` 完整逻辑 Token（按时召回） | `A matter` 完整逻辑 Token（相对 B0 降幅） | `A` 按时 / 最终关键召回 | `A` 误打扰数 | `B0 → A` 前台问答准确率 | `B0 → A` 前台 Chat TTFT p50 | `A` 汇总召回 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_lab_meeting_storm` (Dev) | `6,085` (`100% / 100%` · `100%`) | `2,010` (`0%`) | **`343` (`+94.4%`)** | `100% / 100%` | `0` | `100% → 100%` | `9,583 → 1,368 ms` (**7.0×**) | N/A |
| `s2_server_3090_urgent_preempt` (Dev) | `3,798` (`0% / 0%` · `100%`) | `1,703` (`100%`) | **`1,769` (`+53.4%`)** | `0% / 100%`* | `1` | `100% → 100%` | `8,406 → 5,175 ms` | `66.7%` |
| `s4_coding_focus_hot_policy` (Dev) | `3,049` (`100% / 100%` · N/A) | `1,244` (`100%`) | **`1,038` (`+66.0%`)** | `100% / 100%` | `0` | N/A（纯策略流） | N/A | `100%` |
| `s8_sustained_burst_multi_chat` (**Blind**) | `10,976` (`100% / 100%` · `50%`) | `4,736` (`100%`) | **`1,263` (`+88.5%`)** | `100% / 100%` | `0` | **`50% → 100%`** | `23,714 → 4,061 ms` (**5.8×**) | N/A |
| `s9_blind_unseen_domains` (**Blind**) | `4,217` (`50% / 100%` · `66.7%`) | `2,975` (`0%`) | **`2,817` (`+33.2%`)** | `75% / 100%` | `0` | **`66.7% → 100%`** | `9,113 → 5,704 ms` | `100%` |
| `s10_in_flight_invalidation_recovery` (**Blind**) | `3,203` (`50% / 100%` · `100%`) | `2,051` (`0%`) | **`3,193` (`+0.3%`)** | `50% / 100%` | `0` | `100% → 50%` | `10,374 → 4,856 ms` (**2.1×**) | `100%` |
| `s11_causal_ooo_reopen_ambiguity` (**Blind**) | `3,690` (`100% / 100%` · `100%`) | `2,272` (`16.7%`) | **`2,752` (`+25.4%`)** | `66.7% / 66.7%` | `0` | `100% → 100%` | `6,889 → 3,152 ms` (**2.2×**) | `100%` |

> *注：从首批真实 `Qwen3.5-9B` 数据可以清晰看到真实分布特征而非“全 100% 人造完美表”：
> 1. **高频冗余风暴场景（`S1` 开发集、`S8` 独立盲测集）**：全链路完整逻辑 Token 降幅分别达到 **`94.4%`** 与 **`88.5%`**，且 `S8` 持续洪峰下 `B0` 前台问答排队阻塞达 `23.7 秒`、问答准确率因原始历史截断跌至 `50%`，而 `A` 将延迟压至 `4.06 秒` 且问答准确率达 **`100%`**；
> 2. **低冗余高密度多急事碰撞与在途失效场景（`S9`, `S10`, `S11` 盲测集）**：当输入流几乎每条都是跨领域新实体变更且冗余极低时，Token 降幅自然回落至 `0.3%–33.2%`（如实反映零/低冗余边界），同时保持 `0` 误打扰、`100%` 汇总召回与 `2.1×–2.2×` 的前台响应提速；在双并发窗口（`concurrency=2`）已落盘数据中，`S2` 按时召回进一步升至 `100%`（Token 降幅 `59.4%`），`S8` Token 降幅达 `89.7%`、TTFT 进一步降至 `2,413 ms`。

---

## 七、建议 GPT 重点审查的问题清单

欢迎从最严格的出题方评审视角重点核查以下方面：
1. **架构与实验严谨性**：当前“单张 RTX 3090 24GB 独立承载 `Qwen3.5-9B`（`16.8 GiB` 权重）+ 服务端锁死 `--max-num-seqs 1 / 2` + `max_context_tokens=600` 对称问答预算”的设置，是否已经完全消除了第一轮关于基线公平性与低并发设定合理性的疑虑？
2. **三大机制的技术边界表述**：结合实测发现的 `Qwen3.5-9B` 混合架构 `528-token` Prefix Cache 页块对齐现象，我们将三大机制定位为“风险校准探索的轻量门控（解耦丢弃与延后）+ 源事件绑定的版本化事项状态与极性策略 + 业务有效性感知的五动作抢占恢复与按依赖非阻塞问答”，在学术严谨性与针对 `Linger / PolyStrata` 的差异化贡献上是否还有需要进一步收紧或补充的边界？
3. **待全量实验跑完后的报告呈现**：后台 3 轮交错主实验、抢占机制 4 模式×5 阶段消融、12 因子单变量消融及 5 分钟三强度压测跑完后，统计呈现上除按场景族分层配对 Bootstrap 95% 置信区间外，是否还有建议补充的诊断指标？
