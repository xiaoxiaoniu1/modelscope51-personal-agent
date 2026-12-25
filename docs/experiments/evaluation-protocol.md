# 评测协议、真值隔离与统计规范（v2 Hardening）

本文档定义 `modelscope51-personal-agent` 第二版（`fix/audit-v2-hardening`）的实验设计、数据集划分、防泄漏契约、独立评分器规则、对照基线公平性约束、Token 记账公式与统计检验方法。所有规则在正式真机实验启动前冻结。

---

## 1. 实验目标与科学诚信红线

围绕 **ModelScope AI 公开赛 2027 · 方向五课题 5.1《低并发模型下的事件驱动 Personal Agent 框架与高频信号处理》**，评测协议检验以下核心研究问题：

> 当个人工作站或端侧推理服务受限于低并发槽位（`concurrency = 1..2`）且正在执行后台推理时，面对持续涌入的多模态高频信号、突发用户对话与实时策略变更，系统如何在守住关键事项召回率与问答准确性的前提下，抑制无效唤醒与误打扰、降低前台对话排队延迟，并对被中断的后台任务做出正确的业务有效性恢复决策（续写、重算、改路由、作废或更正）。

### 1.1 四条不可妥协的防泄漏与公正性约束

1. **生产提示词零测试集实体泄漏**：
   - 运行时全部模块（`src/pa/semantic.py`、`src/pa/scheduler.py`、`src/pa/perception.py`、`src/pa/policy.py`、`src/pa/reducer.py`、`src/pa/wake_gate.py`）严禁出现任何评测集专有实体（如 `CA1502`、`B12`、`C05`、`PR #412`、`302会议室`、`顺丰冷链`、`OmniDesk`、`3090` 等）；
   - `perception.py` 默认 `WHISPER_INITIAL_PROMPT = ""`，不注入任何场景词汇；`urgent_hint` 来源先验默认关闭（`use_source_priors = False`），仅在单变量消融 `with_source_priors` 中单独对比；
   - 严禁在运行时代码中根据 `trace_id` 或场景名走定制分支；自动化测试（`tests/` 与 `scripts/verify_counterexamples.py`）静态扫描全部生产提示词与模块源码。
2. **模型可见标识符匿名化（Opaque Aliasing）**：
   - 原始 `event_id`（如 `im://feishu/group-cancel`）与 `evidence_ref` 文件名（如 `media/airport_pa_revert_b12.wav`）绝不直接拼入 LLM 提示词；
   - `PersonalAgentRuntime` 在信号进入时按到达顺序分配单次运行内的不透明别名（`ev#001`、`ref#001`），并对 `observed_text` 中可能回显的原始标识符做边界清洗，仅在本地 SQLite `opaque_mappings` 与 Outbox 溯源字段中还原真实引用以供独立评分器核验。
3. **金标真值与运行时物理隔离**：
   - `PersonalAgentRuntime` 与 `load_trace_signals` 全程不读取 `gold.json`；
   - 仅在单轮回放与 `flush_and_drain()` 完全结束后，由独立模块 `src/pa/evaluator.py` 加载 `gold.json` 对已落盘的 `outbox` 与 `chat_replies` 进行事后打分。
4. **实验状态按 `run_id` 严格分区隔离**：
   - SQLite（WAL）全部 8 张表（`runs`、`seen_events`、`matter_revisions`、`policy_revisions`、`outbox`、`usage_ledger`、`event_decisions`、`opaque_mappings`）均以 `run_id` 为主键前缀分区；
   - 默认 `session_mode="fresh"` 下，即使重复传入同一 `--db-path`，每次运行均分配全新 UUID `run_id`，杜绝历史 `seen_events`、`outbox` 或 `usage_ledger` 跨轮污染；断点恢复（`resume`）与持久化会话（`persistent`）须显式指定模式与目标 `run_id`。
5. **在线对话字段严格隔离（`v2.1-preview` 硬化）**：
   - 评测集 `chat.jsonl` 中的 `related_matters` 与 `query_kind` 属于离线评测分层元数据，真实在线聊天输入并不包含该信息；
   - `PersonalAgentRuntime` 严禁读取 `turn.related_matters` 或基于 `turn.query_kind` 分支，仅允许从自然语言 `turn.text` 与当前运行时内存快照在线推断关联事项与策略更新指令。

---

## 2. 120 条轨迹构建体系、真机计分范围与半部分析设计

全仓共构建 **120 条 `counted_in_suite = true` 的正式评测轨迹**（另含 `1` 条 `golden_meeting_storm` 快速离线冒烟轨迹不计入正式统计），累计 **5,609 条事件信号、303 轮用户 Chat、153 张真实渲染 `.png` 截图、115 段 16kHz 中文 `.wav` 语音**。为避免表述歧义，严格区分以下三个统计口径：
- **已构建轨迹总数（120 条）**：其中 `114` 条（`dev 6 + calibration 6 + blind_test 6 + parametric 96`）均包含真实 `.png` 截图与 `.wav` 语音三模态媒体文件；`stress` 分片的 `6` 条为纯 `.jsonl` 结构化高频多源消息流（无 `.png/.wav` 文件）。
- **独立离线校准轨迹（6 条）**：`C1–C6`（`216` 条事件）仅用于离线计算唤醒门控阈值 $\hat{\tau}_{\alpha}$，不参与在线对话/提醒计分。
- **在线大模型回放计分轨迹（`v2` 已运行 40 条）**：在 `v2` 的 940 次真机运行中，实际进入在线大模型计分的独立轨迹为 **`40` 条**（`S1–S6` 开发集 `6` 条 + `S7–S12` 盲测集 `6` 条 + 参数化分层抽样 `24` 条 + 持续开环压测 `4` 条 `smoke_60s/light/near_saturated/overloaded`；其余 `72` 条参数化轨迹与 `2` 条压测独立副本 `stress_*_rep2` 保留供扩展评测，`v2.1-preview` 另补充正负双极性均衡配对验证）。

| 数据集分片 | 目录路径 | 已构建轨迹数 (`v2` 真机计分数) | 事件 / 对话数 | 真实媒体文件 | 角色定位与隔离约束 |
|---|---|---:|---:|---:|---|
| **开发回归集 (`dev`)** | `benchmarks/traces` (`S1–S6`) | `6` (`6`) | `82 / 8` | `12 PNG + 7 WAV` | 保留原始六个核心场景作为开发回归集；**不再将 `S6` 宣称为未见领域盲测**。已修正 `S5` 文档描述与实际五件急事（导师私聊催表、OmniDesk 数据库容器 OOMKilled、北邮西门冷链快递、AI Agent 实习一面改至 16:00、组会取消改线上交周报）的一致性。 |
| **独立校准集 (`calibration`)** | `benchmarks/calibration` (`C1–C6`) | `6` (离线校准) | `216 / 0` | `36 PNG + 6 WAV` | 含 `event_labels.json` 独立人工布尔标注（`72` 正例 / `144` 负例），专门用于计算唤醒门控阈值 $\hat{\tau}_{\alpha}$；特征权重与阈值确定后冻结至 `wake_gate_calibration.json`，与 `dev`、`blind_test`、`parametric` 零模板重叠。 |
| **独立盲测集 (`blind_test`)** | `benchmarks/blind_test` (`S7–S12`) | `6` (`6`) | `94 / 19` | `9 PNG + 6 WAV` | 覆盖全新领域与机制压力测试：`S7` 低频长时序（冲印店改址 + 末班渡轮提前）、`S8` 持续信号洪峰 + 连续多轮插问、`S9` 未见领域泛化（口腔门诊、高铁检票口二次变更、冷藏柜取货码失效更新、厨房渗水传感告警）、`S10` 后台推理在途期间规则与事项并发失效恢复、`S11` 跨设备乱序到达 + 取消后重开 + 同名实体消歧、`S12` 关联事项提问与无关提问的前台等待延迟对照。 |
| **参数化配对泛化集 (`parametric`)** | `benchmarks/parametric` (`p001..p096`) | `96` (`24`) | `3,840 / 192` | `96 PNG + 96 WAV` | **半部分析（Half-Fraction）因子设计**：`12` 个生活/服务模板族（维修、皮划艇、写真、裁缝、驾校、陶艺、潜水、宠物、剧院、导览、仓储、滑冰）× `4` 档冗余度（`0% / 35% / 70% / 90%`）× `2` 种状态演化轨迹（`ABA` 恢复原值 vs `ABC` 保持新值）= **`96` 条**；其中语义极性 `polarity`（`positive / negative`）按 `(template_family, redundancy_pct)` 奇偶交替绑定而非再乘 2 全交叉（故为 `96` 条而非 `192` 条）。 |
| **五分钟开环压力集 (`stress`)** | `benchmarks/stress` | `6` (`4`) | `1,377 / 84` | 纯 `.jsonl` 结构化流 | 含 `smoke_60s`（60 秒冒烟）及 `light`（300 秒，`75` 事件 + `10` 对话）、`near_saturated`（300 秒 × 2 独立副本，每条 `210` 事件 + `15` 对话）、`overloaded`（300 秒 × 2 独立副本，每条 `420` 事件 + `19` 对话），按预设真实时间戳开环到达，不等待上一请求完成。 |

> [!NOTE]
> **`parametric_24` 抽样公式与极性覆盖披露**：`v2` 实验套件 `qwen35_9b_c1_parametric_24` 按确定性分层索引 `tier = fam_idx % 4; base = fam_idx * 8 + tier * 2 + 1` 从 12 个模板族各抽取 1 对 `(ABA, ABC)`（共 24 条：`p001, p002, p011, p012, p021, p022, p031, p032, p033, p034, p043, p044, p053, p054, p063, p064, p065, p066, p075, p076, p085, p086, p095, p096`）。该子集在模板族（12 族各 2 条）、冗余度（四档各 6 条）与 `ABA/ABC`（各 12 条）上完全均衡，但因 `fam_idx` 与 `tier` 奇偶性一致，**24 条均落在 `polarity = "positive"` 子集（`positive = 24, negative = 0`）**。因此 `78.50%` 仅代表 24 条正向极性分层子集的实测表现，不可外推宣称为全部 96 条的结论；`v2.1-preview` 专门增补了正负极性 1:1 配对（`4 positive + 4 negative`）真机对照实验。

每个轨迹目录内的 `manifest.json` 均记录规范化 `sha256` 及 `events.jsonl`、`chat.jsonl`、`media/*` 逐文件 SHA-256 校验和；实验运行器在加载时强制校验输入哈希并将其写入 `raw_runs.jsonl`。

---

## 3. Gold Schema v2 与确定性独立评分器（`src/pa/evaluator.py`）

为彻底消除初版 `must_contain_any` 造成的“时间/地点答对一半即满分”“肯定否定颠倒仍命中”“一条合并通知只能认领单个事项”三类失真，`gold.json` 升级至 Schema v2，每个金标事项显式声明：

- `matter_id`、`event_type`、`expected_action`（`notify / digest / silent`）；
- `required_fields`（每个字段列出同义等价可接受词表，**必须全部同时满足**）；
- `forbidden_fields`（历史作废值或冲突干扰值，如已作废的旧登机口 `C05`、旧会议时间 `09:30`、已失效取货码 `4621`）；
- `effective_status`（`active / cancelled / reopened / resolved`）与 `polarity`（`failure / success / neutral`）；
- `earliest_valid_time_ms`、`delivery_deadline_ms`、`evidence_requirements`、`allowed_merge_group`；
- `expected_final_state`、`expected_chat_answers`、`expected_digest_items`。

### 3.1 分句极性与历史值消歧规则

1. **分句级否定与历史撤回识别（`analyze_clauses`）**：评分器将模型输出切分为独立语义子句，在子句内识别否定词（`不/未/没有/禁止`）、取消/作废词（`取消/作废/失效/原为/旧值`）与恢复/重开词（`恢复/重开/改回`）。
   - 若回答“CI 全部通过”而金标 `polarity="failure"`，因缺少故障极性判定失败并计入误打扰；
   - 若回答“B12 已作废，请前往 C05”，子句分析识别出 `B12` 被标记为作废且有效子句指向 `forbidden_field = C05`，判定为**错误提醒（误打扰 +1）且关键事项漏报（遗漏 +1）**；
   - 若合法提醒“原 C05 已作废，现恢复为 B12”，子句分析确认 `C05` 仅出现在被显式标记为历史/作废的子句中，而有效子句同时满足 `CA1502 + B12`，予以正确通过。
2. **多事项合并通知与防重复计分**：单条合法合并通知可按子句上下文同时认领多个无误导的金标事项，但每个 `matter_id` 至多被认领一次；含任何错误事实或禁用旧值的通知先被标记为 `false_interruption`，不得认领正确分。
3. **提醒时效三分法**：以用户实际可见的 `OutboxEntry.delivered_ms` 核验截止时间：
   - **按时命中（On-Time Hit）**：事实正确、证据完整且 `earliest_valid_time_ms <= delivered_ms <= delivery_deadline_ms`；
   - **迟到命中（Late Critical）**：事实正确但 `delivered_ms > delivery_deadline_ms`（计入 `critical_recall`，不计入 `on_time_critical_recall`）；
   - **完全漏报（Missed Critical）**：全程未投递正确提醒。
4. **无有效分母时严格记为 `N/A`（`None`）**：如 `S4` 无用户问答（仅策略变更指令）则 `chat_accuracy = None`；`S1/S3/S5/S8/S12` 无到期延后汇总义务则 `digest_recall = None`。聚合统计仅在非空配对样本上求均值，绝不把空分母当作 `100%` 混入均值。

---

## 4. 对称基线体系、上下文/输出预算与业务义务对齐

所有方法在同一模型权重（`Qwen/Qwen3.5-9B`）、同一采样与非思考配置（`temperature=0.0`、`enable_thinking=false`）、同一感知结果（Apple Vision OCR + 2.2× ROI 复核 + `whisper.cpp`）、同一到达时间轴、同一初始事项快照、同一实时规则引擎与**同一问答上下文 Token 预算（`max_context_tokens = 600`，全量已运行日志 `metadata.config.max_context_tokens` 100% 为 `600`）**下运行，且承担完全一致的四项业务义务（**即时提醒、延后汇总、前台问答、实时策略更新**）。

各请求用途（`purpose`）的输出生成上限（`max_tokens`）与服务端实测问答上下文长度透明披露如下：
- **前台问答（`chat_qa`）**：全部方法统一 `max_context_tokens = 600`、`max_tokens = 220`（服务端实测含系统提示词的 `prompt_tokens`：无状态基线 `B0/B1/B2/C0` 为 `292~532`、中位数 `418`；有状态方法 `B3/A` 为 `137~413`、中位数 `253~266`）；
- **到期汇总（`digest`）**：全部方法统一 `max_tokens = 128`；
- **信号侧处理**：`signal_direct = 110`（`B0/B1`）、`signal_batch = 160`（`B2`）、`signal_matter = 96`（`B3/A`）、`semantic_extract = 1024`（`A-v2`；`v2.1-preview` 收紧为 `min(420, 140 + 95 * len(batch))` 以防异常长输出活锁）。

| 代号 | 运行时 `policy_mode` / 开关 | 机制定义与公平性对齐说明 |
|---|---|---|
| **`B0`** | `direct` | **逐条直推 + FCFS**：每条到达信号独立触发一次模型判断；非抢占先来先服务；前台问答拼接截至 `asked_ms` 按时间序截断至 `600-token` 预算的原始观测历史；策略到期或流结束时对延后信号同样执行 `digest` 汇总。 |
| **`B1`** | `direct_priority` | **逐条直推 + 前台队列优先**：调用次数与提示词同 `B0`，但前台问答在等待队列中排在尚未开始的后台请求之前（无在途流式抢占）。 |
| **`B2`** | `custom_window` | **自建固定窗口合批 + 精确去重 + 前台优先**（注：**明确标记为本项目自建固定时间窗策略，非 Linger 原生代码实测**）：按固定窗口合并到达信号并消除精确重复文本/帧哈希，前台队列优先，问答上下文与汇总义务同 `B0`。 |
| **`B3`** | `deterministic_no_crc` | **轻量确定性状态归约（无保形门控校准、无 Stage-B Guided-JSON 语义提取）**：隔离确定性规则状态机与保形风险校准门控、受约束语义归纳之间的贡献边界。 |
| **`C0`** | `chat_only` | **无后台负载纯前台问答参考线**：不执行后台提醒或汇总推理，仅测量无后台竞争时的前台问答延迟下界与仅靠历史记录问答的基准表现。 |
| **`A` (`A-v2` / `A-fix`)** | `matter` (`enable_policy_prerouting=False`) | **完整方案（未开启策略预路由）**：保形风险校准唤醒门控 + 版本化事项状态与语义策略管理 + 单槽流式断连抢占与业务状态有效性感知恢复 + 按事项依赖关系的非阻塞前台问答 + Outbox 投递前二次核验（`A-fix` 在 `A-v2` 基础上仅消除离线字段依赖并修复等待/恢复/排队老化边界）。 |
| **`A-preroute`** | `matter` (`enable_policy_prerouting=True`) | **`v2.1-preview` 新增策略预路由（Policy Pre-routing）**：在 `A-fix` 基础上开启 `PolicyPreRouter`，对免打扰/选择性提醒期间确认无告警、无极性反转、无跨模态冲突、不命中关注词与活跃事项的高置信度普通消息跳过即时 Stage-B 提取，保留完整证据链进入延后汇总与问答可见快照，并在规则修改或到期时动态补验提升。 |

---

## 5. 对称 Token 记账与核心指标定义

### 5.1 全链路逻辑 Token（主指标）

主指标定义为单次运行内**所有模型请求与所有尝试**（含信号判断、Stage-B 语义状态提取、提醒生成、LLM 策略编译、前台问答、到期汇总、被抢占中断的半截请求、断点续写请求、从零重算请求及流结束排空阶段）的完整逻辑 Token 总和：

$$\text{All Logical Tokens} = \sum_{u \in \mathcal{U}_{\text{all}}} \bigl(u.\text{prompt\_tokens} + u.\text{completion\_tokens}\bigr)$$

其中 $u.\text{prompt\_tokens} = u.\text{uncached\_prompt\_tokens} + u.\text{cached\_tokens}$。

- **冻结降幅公式**：在每个预先冻结的数据集分片 $\mathcal{S}$ 上，统一采用总和比定义降幅：
  $$\text{Token Saving}(\mathcal{S}) = 1 - \frac{\sum_{r \in \mathcal{S}} \text{AllLogicalTokens}(A, r)}{\sum_{r \in \mathcal{S}} \text{AllLogicalTokens}(B_0, r)}$$
- **细粒度分账与互斥/状态双维拆解**：
  1. **按请求用途（`purpose`）互斥拆分**：`signal_direct / signal_batch / signal_matter` + `semantic_extract`（Stage-B）+ `policy_compile` + `chat_qa` + `digest` 各用途之和严格等于 `All Logical Tokens`；
  2. **按尝试状态与估算来源子集标注**：`preempted_tokens`、`restart_tokens`、`resume_tokens`、`server_reported_tokens` 与 `estimated_tokens` 为上述请求的执行状态标签子集，不可与用途 Token 重复相加；
  3. **Prefix Cache 字段缺失标注规范**：当推理引擎（如 `vLLM 0.26.0` 在 `Qwen3.5-9B` 混合 Mamba `align` 528-token 页模式下）未在流式 SSE `usage.prompt_tokens_details` 中回填 `cached_tokens` 时，客户端逐请求缓存命中列统一标为 **`N/A（SSE 未回填）`**，绝不把字段缺失误写为“服务端 0 缓存命中”，并将引擎服务端日志输出的聚合缓存命中率按对应实验套件单独说明。
- **中断流记账**：当客户端主动执行 `socket.SHUT_RDWR` 中断 SSE 流、服务端未能在断开前返回最终 `usage` 块时，该次半截尝试严格标记 `usage_source = "tokenizer_estimated"` 并按实际发送的 `messages` 与已接收流式文本块计量，绝不漏记为 `0`，也绝不冒充 `server_reported`。
- **对称缓存原则**：绝不单方面从 `A` 中扣除 `cached_tokens` 后去同 `B0` 的完整逻辑 Token 比较；同时明确区分服务端报告的 Prefix Cache 命中 Token 数与实际硬件算力/能耗（因混合线性注意力块对齐等机制，未缓存 Token 数不等同于物理能耗比例）。
- **感知开销单列披露**：Apple Vision OCR（含 2.2× Lanczos ROI 二次重验）与 `whisper.cpp` 语音转写的调用次数 `perception_calls` 及累计耗时 `perception_total_ms` 独立记录披露。

### 5.2 唤醒门控、时延与恢复指标

- **唤醒门控指标**：
  - `Permanent Drop FNR`：真实关键正例被低于 $\hat{\tau}_{\alpha}$ 永久丢弃的比例（仅在含逐事件真值标签的校准/评估集上计算）；
  - `True Negative Filter Rate`：真实非关键负例被低于 $\hat{\tau}_{\alpha}$ 过滤的比例（分母为负例总数）；
  - `Overall Wake Suppression Rate`：全部输入信号中未唤醒主模型的比例（分母为全部输入信号数，不再与无效唤醒识别率混用）；
  - `Deferred Rate`：落入 $[\hat{\tau}_{\alpha}, \tau_{\text{defer}}(\hat{\rho}_t))$ 被负载调制滑入延后汇总的比例。
- **前台对话四阶段时延指标与聚合口径区分**：
  - `First Visible Token`（`first_visible_token_ms - asked_ms`）：从用户提问时刻（含依赖等待与网关排队）到首个可见字符到达的完整用户感知耗时；
  - `First Meaningful Token`（`first_meaningful_token_ms - asked_ms`）：剥离空白与思考块后的首个有效语义字符耗时（系统严禁发送“正在处理，请稍等”等伪回执）；
  - `First Correct Fact / Final Answer Latency`（`done_ms - asked_ms`）：完整事实输出完成耗时；
  - `Waited Dependency Latency`（`waited_dependency_ms`）：按事项依赖图等待在途相关更新完成的显式屏障耗时。
  - **统计汇总严格区分两种口径**：① **各轨迹 TTFT P50 的算术均值**（如 `S1–S12` 排除无问答的 `S4` 后 `n = 33` 轮轨迹中位数的均值，避免多轮对话轨迹权重过大）；② **合并全部问答轮次的总体分位数 P50 / P95**（如 `n = 66` 轮；单轮问答数 `< 20` 的压测则直接披露逐轮延迟并按无关提问 / 关联提问拆组报告）。

---

## 6. 随机交错重复与分层配对 Bootstrap 统计

1. **三随机种子交错执行**：主实验（`concurrency = 1` 与 `concurrency = 2`）分别在 `seed ∈ {51, 52, 53}` 下完成三次独立重复；每轮按种子打乱轨迹执行顺序，并在同一轨迹块内连续交错执行全部对照方法，抵消 GPU 温度与系统背景抖动。
2. **按场景族分层的配对簇级 Bootstrap（Stratified Cluster Paired Bootstrap）**：
   - 以 `(split, is_boundary_counterexample)` 为分层（`dev/regular`、`dev/boundary`、`blind_test/regular` 或参数化集的冗余度层 `parametric/red_*`），以独立轨迹或配对 `pair_id` 为重采样簇（Cluster），将同轨迹多次重复种子捆绑重采样 `2,000` 次，输出点估计与 `95%` 百分位置信区间 `CI95 = [P2.5, P97.5]`，避免把同一轨迹的重复运行误当作独立样本夸大显著性。
