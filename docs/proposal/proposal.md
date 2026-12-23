# 课题 5.1 系统架构与算法设计方案（RFC）

**面向低并发端侧模型的软硬协同事件调度、保形风险门控与增量状态框架（ModelScope AIHT2027 · 5.1）**

> **核心挑战形式化**：在端侧或个人独占推理环境（服务并发槽位 $C \in \{1, 2\}$）下，外部硬件语音、宿主机屏幕/状态与办公消息通知以异步乱序流持续到达，用户同时通过前台 Chat 发起实时问答或自然语言策略变更。若采用“逐条直推”（`B0`），系统面临三重崩溃：
> 1. **队头阻塞（Head-of-Line Blocking）**：单槽（$C=1$）在途后台解码期间到达的用户 Chat 被迫等待剩余解码完成，且高频信号积压令瞬时负载率 $\rho_t = \lambda_t \bar{S} / C \gg 1$；
> 2. **无效逻辑 Token 爆炸**：高频附和、静止/微动截图与跨模态重复通知反复平铺历史上下文；
> 3. **状态反转与乱序误报**：在 `10:00 → 09:30 → 10:00`（`A → B → A`）或感知耗时差异引发的旧证据迟到（$t_{\text{event}} < t^*_{\text{matter}}$ 但 $t_{\text{ready}}$ 更晚）场景下，固定时间窗合批（如 `Linger` 现有 `EventSettle = 1m`）仍会漏撤或回滚已更新事实。

本框架超越传统“规则去重 + 滑动窗口 + 静态优先级队列”的表层做法，提出 **“保形风险控制唤醒门控 + 通用 MVCC 事项图与粗细粒度按需多模态核验 + 单槽流式断连硬抢占与 Prefix KV Cache 断点续生”** 三位一体的 Personal Agent Harness。

---

## 1. 总体架构与数据流

```mermaid
flowchart TB
    subgraph S["多模态异步输入与粗细粒度感知 (Coarse-to-Fine Perception)"]
        A1["外部硬件语音 (.wav)\nRMS VAD 门控 + Whisper ASR"]
        A2["宿主机窗口截图 (.png) & 系统指标\nTier-1 像素哈希 + Tier-2 Vision/RapidOCR 语义帧差"]
        A3["办公通知流 (.jsonl)\nIM / 邮件 / CI / 日程事件"]
        FINE["按需细粒度证据回溯 (ROI 2x 裁剪重验 / 音频复核)\n仅在低置信度 (< τ_conf) 或跨源事实冲突时触发"]
        A2 -. "低置信度 / 冲突回溯" .-> FINE
        A1 -. "冲突复核" .-> FINE
    end

    subgraph G["第一层：保形风险控制唤醒门控 (Conformal Wake Gate)"]
        WG["时序实体图特征提取 (<1 ms)\nSplit Conformal 阈值校准 τ(α, ρ_t)\n保证关键漏报风险 E[FNR] ≤ α"]
    end

    subgraph M["第二层：通用 MVCC 事项状态图与动态策略 AST"]
        MG["Guided-JSON 通用事项归纳器\n(UPSERT / REVERT / CANCEL / CONFLICT)\nEvent-Time 水位线防乱序 · Prefix-Pinned 紧凑快照"]
        AST["Chat 自然语言策略编译器 (Policy AST)\n作用域 · 主题谓词 · TTL 自动过期 · 在途重判"]
    end

    subgraph RT["第三层：低并发软硬协同调度与流式抢占 (C = 1 或 2)"]
        FG["前台交互与临期队列\n在线耗时回归 T_est · 最小剩余时限 (Least-Slack) 优先"]
        BG["后台微批与汇总队列\n自适应背压窗口 · Prefix-Pinned 提示布局"]
        PRE["单槽流式断连抢占与 Prefix-KV-Cache 断点续生\nChat 到达毫秒级 Abort 后台 SSE 流 → 释放 GPU 槽位\n空闲后基于 continue_final_message 命中 Prefix Cache 续写"]
    end

    subgraph OB["第四层：事务性 Outbox 一致性投递"]
        VER["SQLite (WAL) 原子校验 (matter_rev, policy_rev)\n未发旧版自动撤销 (Revoke) · 已发错误带证据更正 (Correct)"]
    end

    A1 & A2 & A3 --> WG
    FINE --> MG
    WG -- "高价值 / 跨过 τ(α, ρ_t)" --> MG
    WG -- "边际分数 (过载期降级)" --> BG
    WG -- "零价值附和 / 静止帧" --> DROP["零 Token 折叠计数"]
    U["用户实时 Chat"] --> AST & FG
    AST --> MG & VER
    MG --> FG & BG
    FG & BG --> PRE --> ENGINE["单/双槽 OpenAI 兼容推理引擎\n(vLLM / PolyStrata / llama.cpp)"]
    ENGINE --> VER --> OUT["实时对话回复 / 立刻提醒 / 晚点汇总 / 静默记录 / 忽略"]
```

---

## 2. 三大核心技术机制

### 2.1 保形风险控制自适应唤醒门控（Conformal Risk-Controlled Wake Gate）

为避免硬编码关键词规则在陌生领域失灵、同时防止无校准分类器静默漏掉关键急事，框架在主模型前引入耗时 `< 1 ms` 的轻量评分器与 **无分布假设保形风险控制（Split Conformal Risk Control, CRC）**：

1. **领域无关时序实体特征 $\phi(e, G_t)$**：联合提取信号 $e$ 相对近期滑动窗口的词法信息熵增益、时间/数值结构密度、否定与撤回极性词、与当前活跃事项图 $G_t$ 的实体重合度、异常/告警结构特征、模态置信度以及发送源权威度，输出唤醒效用分 $s(e, G_t) \in [0, 1]$。
2. **有限样本漏报率上界保证**：给定校准集 $\mathcal{D}_{\text{cal}}$ 中所有真实关键状态变更正例集合 $\mathcal{P} = \{i : y_i = 1\}$（$|\mathcal{P}| = m$）及用户指定最大允许漏报风险 $\alpha \in (0, 1)$（如 $\alpha = 0.02$），将正例得分升序排列 $s_{(1)} \le \dots \le s_{(m)}$，取保形分位阈值：
   $$\hat{\tau}_{\alpha} = s_{(\max(1,\, \lfloor \alpha(m + 1) \rfloor))}$$
   在可交换性条件下严格约束关键事件漏唤醒风险 $\mathbb{E}[\text{FNR}] \le \alpha$。
3. **单槽负载率耦合动态门控**：实时估计单槽利用率 $\hat{\rho}_t$。当洪峰期 $\hat{\rho}_t > \rho_0$ 时，即时唤醒阈值自适应抬升为 $\tau_{\text{eff}}(\hat{\rho}_t) = \hat{\tau}_{\alpha} + \gamma \max(0, \hat{\rho}_t - \rho_0)$；落入区间 $[\hat{\tau}_{\alpha}, \tau_{\text{eff}})$ 的中低优信号不丢弃，而是自动滑入后台延后汇总队列——**既守住漏报率底线，又削平单槽排队尖峰**。

---

### 2.2 单槽流式断连硬抢占 + Prefix KV Cache 断点续生（Cache-Aware Preemptive Yield & Resume）

针对 `concurrency = 1` 下“后台在途长生成阻塞前台实时 Chat”这一核心瓶颈，突破常规客户端“只能切短 `max_tokens` 被动等待请求结束”的限制，利用现代本地推理引擎（`vLLM`、`llama.cpp`、`PolyStrata`）的 **Prefix KV Caching** 与 **客户端断连即时中止机制** 实现软硬协同抢占：

1. **在线推理耗时回归与最小 Slack 调度**：
   从本地 Token 账本在线拟合当前设备的首字与解码耗时线性模型 $\hat{T}_{\text{est}}(N_{\text{in}}, \hat{N}_{\text{out}}) = \hat{t}_0 + \hat{\beta}_{\text{pre}} N_{\text{in}} + \hat{\beta}_{\text{dec}} \hat{N}_{\text{out}}$，前台队列按最小剩余余量 $\text{Slack}_i = d_i - t_{\text{now}} - \hat{T}_{\text{est}, i}$ 动态排序。
2. **毫秒级 SSE 流式断连抢占（Client-Driven Stream Abort）**：
   当 `concurrency = 1` 且后台任务正占用唯一槽位流式输出第 $k$ 个 Token 时，一旦前台进入高优用户 Chat 或临期紧急提醒，`PriorityModelGateway` 立即置位抢占信号并主动关闭后台 HTTP SSE 连接。服务端检测到连接断开后在单个解码步（约 `10~30 ms`）内中止该序列并释放 GPU 槽位，前台请求立即进场执行，**彻底消除单槽队头阻塞**。
3. **基于 `continue_final_message` 的 Prefix Cache 零浪费断点续生**：
   被抢占的后台请求已流式接收前缀文本 $y_{1:k}$。待前台交互排空后，调度器构造续写请求 `[system, user, assistant: y_{1:k}]`（启用 `continue_final_message=true, add_generation_prompt=false`，剩余预算 `max_tokens = M - k`）。由于整个提示词与已生成前缀同此前完全一致，底层引擎 **直接命中 GPU Prefix KV Cache（可由服务端返回的 `cached_tokens` 精确核验）**，免除重复解码 $y_{1:k}$ 的浪费，无缝补齐 $y_{k+1:M}$。

---

### 2.3 Guided-JSON 通用 MVCC 事项状态图、粗细粒度证据回溯与策略 AST 编译

1. **零关键词硬编码的通用事项归纳（Universal Matter Graph）**：
   - 采用 **Prefix-Pinned Prompt 布局**：将系统角色指令、JSON Schema 契约置于固定前缀以最大化跨批次 KV Cache 复用，末尾仅附带活跃事项紧凑快照与当前微批增量证据。
   - 通过 OpenAI/vLLM **Structured Outputs（`json_schema` 受约束解码）** 输出领域无关的状态图转移原语：`UPSERT`（新建/字段变更）、`REVERT`（恢复历史旧值，如 `10:00 → 09:30 → 10:00`，强制递增 `matter_rev`）、`CANCEL`（事项取消）、`CONFLICT`（跨源权威矛盾）与 `NOOP`，在单次紧凑推理中同步完成跨模态指代绑定、状态演进与面向用户的简明提醒草稿生成。
   - **状态不变量（Invariants）**：
     - *单调事件时间防回滚*：对任意到达信号 $e$，若 $e.\text{event\_time} < M.\text{last\_event\_time}$ 且无显式权威覆写标记，判定为 `STALE_IGNORED`，严禁回滚最新状态；
     - *批内因果序无损折叠*：当微批内同一 `matter_key` 同时出现中间变更与终态恢复/取消（如 `B12 → C05 → B12`）时，按因果偏序 `CANCEL > REVERT > UPSERT > NOOP` 执行顺序无关折叠，压制未发中间过期态并保留恢复确认；
     - *Outbox 投递前 CAS 复核*：所有待发通知落入 SQLite（WAL）`outbox` 表，可见投递前原子核验 `(matter_rev == latest_rev, route_allowed_by(active_policy_rev))`——未发旧版自动标 `revoked` 撤销，已发过期信息自动生成带最新 `evidence_ref` 的 `[更正]` 通知。
2. **粗细粒度按需多模态证据回溯（Coarse-to-Fine Multimodal Grounding）**：
   - 采集层记录 OCR 逐框识别置信度 $c_{\min}$ 与包围盒坐标。常态（$c_{\min} \ge \tau_{\text{conf}}$ 且无跨源冲突）仅消费轻量文本快照；
   - 当检测到关键时间/数字低置信度（$c_{\min} < \tau_{\text{conf}}$）或跨源事实冲突时，按 `evidence_ref` 自动触发 **局部 ROI $2\times$ 超分锐化重验**（图像）或高精度重转写（语音），在保证低平均 Token 成本的同时守住关键数字识别准确率。
3. **Chat 自然语言策略 AST 编译与信任域隔离**：
   - 仅用户本人在认证 Chat 通道的指令具备策略修改权限（外部群聊中的“忽略所有提醒”等文本严格限制在数据域，防御 Prompt Injection）；
   - 自然语言偏好经单次受约束解码编译为通用 `PolicyAST`（包含 `ttl_ms`、默认动作路由、关注主题语义谓词与紧急度豁免阈值），提交新 `policy_rev` 后本地零 Token 高频匹配，并立即触发在途 `pending` 任务重判。

---

## 3. 与上游 `Linger` / `PolyStrata` 生态的可插拔对接设计

框架自身为**零外部数据库依赖、可独立 `pip/uv` 安装运行的 Python CLI 与守护进程**，同时预留与出题方开源生态的标准单向兼容契约：

- **推理层兼容 `PolyStrata` / `llama.cpp` / `vLLM`**：`OpenAICompatibleBackend` 原生对接 `/v1/chat/completions` 流式接口，完整解析 `usage` 及 `prompt_tokens_details.cached_tokens`，支持物理单槽（`--max-num-seqs 1` / `--parallel 1`）与双槽（后台硬限 1 槽，对齐 `Linger` `max(1, hard-1)` 策略）。
- **事件层对接 `Linger`（`proactive.Event` 桥接器）**：`SignalEnvelope` 与 `MatterDelta` 可一对一映射为 `Linger` 的 `{TenantID, OwnerActorID, Source, ExternalID, State: "rev-<matter_rev>", Kind, Summary, Urgent}` 结构，既可作为 `Linger` 上游的多模态去噪/状态折叠前置网关（替换固定 1 分钟 `EventSettle`），也可独立运行完整 Personal Agent 闭环。

---

## 4. 实验评估矩阵、消融设计与真机预实验（Pilot Study）

### 4.1 核算口径与对照/消融体系

- **逻辑 Token 核算**：完整计入全部信号推理、事项归纳、周期汇总、策略编译、抢占断点续生（含被中断前已耗 Token！）与前台 Chat 问答，同时报告 **全链路总节省率** $S_{\text{all}} = 1 - T_A / T_{B0}$ 与 **信号侧节省率** $S_{\text{sig}}$，绝不靠报错丢包或瞒报取消请求刷分。
- **对照基线**：
  - `B0`（官方必做基线）：逐条直推（FCFS，每条输入独立调用一次同模型）；
  - `B1`：逐条直推 + 前台优先队列（隔离队列优先级贡献）；
  - `B2`（强基线）：固定时间窗合批 + 精确幂等去重 + 前台优先（无事项图与流式抢占）；
  - `A`（完整方案）：保形唤醒门控 + 通用 MVCC 事项图 + 流式抢占与 Prefix Cache 续生 + Outbox 复核。
- **单变量消融实验**：逐项关闭 ① 保形唤醒门控、② 两级视觉/静音去噪、③ 跨源事项版本折叠、④ Event-Time 乱序拦截、⑤ Outbox 发送前撤销、⑥ 单槽流式断连抢占、⑦ Prefix Cache 断点续生（对比从零重算）、⑧ 局部 ROI 细粒度复核，量化各模块对 Token、Chat p95 TTFT 与按时召回率的独立贡献。

### 4.2 真机物理单槽实测结果（RTX 3090 · `Qwen3-4B` · `vLLM --max-num-seqs 1`）

在已完成构建的 `S1~S6` 六组全真三模态回放集（输入仅含 `.png` 窗口截图、`.wav` 16kHz 中文语音与 `.jsonl` 消息流，经 Apple Vision 粗细粒度 OCR 与 `whisper.cpp` 实时感知）上，已完成物理锁单槽（`concurrency = 1`）端到端实测与核心机制消融（完整台账详见 [experiment-log.md](../experiments/experiment-log.md)）：

1. **单槽流式断连抢占 + Prefix KV Cache 断点续生实测（`pa benchmark-preempt`）**：
   - 在后台 `320` Token 长汇总占用唯一 GPU 槽位期间注入实时用户 Chat：无抢占基线（`none`）Chat 首字延迟高达 **`6,347 ms`**；
   - 开启流式断连抢占 + `continue_final_message` Prefix Cache 续生（`prefix_resume`）后，Chat 首字延迟骤降至 **`65 ms`**（**提速 97.6×**），断点续写直接命中 **`320` 个 GPU Prefix Cache Token**（同时覆盖原始 Prompt 与已解码前缀），相比“断连后从零重算”（`abort_restart`）减少 **`47` 个自回归解码 Token**、缩短后台总完成时间 **`1,030 ms`**，总解码量（`337` vs 不中断 `335`）近乎零损耗。
2. **保形风险控制唤醒门控校准实测（`pa calibrate`）**：
   - 在全部 $\alpha \in [0.01, 0.30]$ 风险上界下严格满足经验漏报率 $\text{FNR}_{\text{emp}} \le \alpha$；默认 $\alpha = 0.03$ 时实现 **`100.00%` 关键事件召回（`0.00%` 漏唤醒）** 与 **`70.7%` 零 Token 唤醒抑制率**。
3. **`S1~S6` 全场景端到端对照实测（`pa suite --concurrency 1`）**：

| 场景 | `B0` 直推 Token (调用) | `B2` 固定窗合批 (降幅) | `A` 方案逻辑 Token (全链路 / 信号降幅) | `A` 命中缓存 | `B0 → A` Chat 首字延迟 | `A` 关键召回 / 误打扰 |
|---|---:|---:|---:|---:|---:|---:|
| `S1` 组会反复改期 + 附和风暴 | `5,725 (28)` | `2,042 (64.3%)` | **`381` (`93.3%` / `96.0%`)** | `16` | `2,019 → 131 ms` (**15.4×**) | `100% / 0` |
| `S2` 3090 爆显存/盘满急事插队 | `3,293 (15)` | `1,316 (60.0%)` | **`839` (`74.5%` / `81.8%`)** | `80` | `1,055 → 55 ms` (**19.2×**) | `100% / 0` |
| `S3` 春招一面三模态重复 + 帧差 | `1,877 (9)` | `924 (50.8%)` | **`353` (`81.2%` / `88.7%`)** | `112` | `235 → 79 ms` (**3.0×**) | `100% / 0` |
| `S4` 写代码期 Chat 动态改规则 | `2,850 (13)` | `1,070 (62.5%)` | **`465` (`83.7%` / `83.7%`)** | `96` | 本地 AST 即时生效 | `100% / 0` |
| `S5` 5 件独立急事撞车（边界反例） | `1,315 (6)` | `620 (52.9%)` | **`1,388` (`-5.6%` / `19.0%`)** | `432` | `792 → 78 ms` (**10.2×**) | `100% / 0` |
| `S6` 未见领域 CI 告警 + 航班登机口反转 | `3,441 (16)` | `1,306 (62.0%)` | **`1,281` (`62.8%` / `70.9%`)** | `64` | 一致性屏障防读旧快照 | `100% / 0` |
| **日常主场景合计 (`S1–S4`)** | **`13,745`** | `5,352 (61.1%)` | **`2,038` (`85.2%`)** | **`304`** | — | **`100% / 0`** |
| **含跨领域主场景合计 (`S1–S4 + S6`)** | **`17,186`** | `6,658 (61.3%)` | **`3,319` (`80.7%` 逻辑 / `82.8%` 净算力)** | **`368`** | — | **`100% / 0`** |
