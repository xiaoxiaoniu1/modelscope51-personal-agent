# 课题 5.1 原型（Commit `1132ea8`）独立代码审计报告（Pre-Fix Audit）

- **审计基线版本**：`1132ea8`（分支 `main` 原始快照，已归档实验台账至 [experiment-log-1132ea8.md](../experiments/archive/experiment-log-1132ea8.md)）
- **独立诊断复现命令**：`uv run python /Users/xx/Downloads/check_pa_51.py .`（实测触发全部 **10 / 10** 项构造反例）
- **审计人**：AGY（技术负责人 / 架构师独立核查）

---

## 一、总体审计结论

经逐文件走读 `src/pa/*.py`、`scripts/*`、`benchmarks/traces/s1..s6`、`docs/*` 并实际运行 `check_pa_51.py`，GPT 初筛审查报告指出的**核心评测可信度、基线公平性、统计校准断层、批内因果归并漏洞及实验隔离缺陷均真实成立**；同时有 2 处细节需在工程修复中做精准区分（① 原实验并非在 `events.jsonl` 中直接灌入 `gold.json`，而是通过系统提示词、Whisper 热词和文件名引入了测试集实体先验；② `vLLM` 的 Prefix Cache 命中与 SSE 断连首字加速在微基准中确实存在，但缺少服务端释放确认计时、长 Prefill 异步断连及恢复前的业务版本有效性重判）。

下文逐项登记 **16 项具体问题**的定位、复现、成立判定、修复方案与验收条件。

---

## 二、逐项问题审计清单

### P0-1 · 生产系统提示词与 Whisper 初始提示词泄漏测试集特定实体
- **问题描述**：
  1. `src/pa/semantic.py` 中 `SEMANTIC_EXTRACTOR_SYSTEM_PROMPT` 直接写有 `如CI故障与航班变动`、`如C05改回B12`、`如ci:pr-412`；`POLICY_COMPILER_SYSTEM_PROMPT` 列举了 `'组会','面试','3090','服务器','CI','GitHub','航班','登机口'`。
  2. `src/pa/perception.py` 中 `WHISPER_INITIAL_PROMPT` 直接写有 `201会议室、302会议室、3090服务器、AI Agent实习一面、顺丰冷链、CA1502航班、登机口B12、C05、GitHub PR`。
  3. 模型可见的用户提示词直接拼接了带答案线索的 `event_id`（如 `flight-voice-b12`、`cal-iv-f4-1530`）与 `evidence_ref`（如 `media/feishu_cal_0930.png`、`media/airport_pa_revert_b12.wav`）。
- **涉及文件与函数**：`src/pa/semantic.py` (`SEMANTIC_EXTRACTOR_SYSTEM_PROMPT`, `POLICY_COMPILER_SYSTEM_PROMPT`, `extract_universal_matter_ops`)、`src/pa/perception.py` (`WHISPER_INITIAL_PROMPT`, `run_whisper_asr`)、`src/pa/scheduler.py` (`_handle_direct_b0`, `_run_window_batch_b2`, `_settle_and_dispatch_matter`)。
- **复现方法**：静态扫描上述常量并捕获发往 `backend.generate` 的 `system_prompt` / `user_prompt`；观察 `S6` 虽未在 `reducer.py` 写死关键词，但提示词已含 `ci:pr-412` 与 `C05/B12` 示例。
- **严重程度**：`P0`（严重损害“未见领域泛化”结论可信度）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 彻底清除所有系统提示词中的测试实体与场景示例，改为纯结构/语义角色定义；
  2. `WHISPER_INITIAL_PROMPT` 默认置空（或仅保留无实体普通话标点提示），将个性化热词与 `urgent_hint` 抽离为显式可选开关 `--use-source-priors`，默认关闭并分表对比；
  3. 在运行时引入不透明引用映射（`ev#001`、`ref#001`），严禁将原始文件名或 `event_id` 暴露给任何 LLM Prompt，仅在 Outbox 审计层还原真实证据路径；
  4. 将 `MockLowConcurrencyBackend` 抽离至独立 `src/pa/mock_backend.py`，原 `S1–S6` 统一定位为**开发回归集**。
- **验收条件**：新增 `tests/test_no_leakage.py` 自动扫描源码与捕获运行期全部 Prompt，断言零测试集特定实体、零原始媒体文件名泄漏。

---

### P0-2 · 评分器仅做 `must_contain_any` 单词命中且单通知仅认领单事项（反例 1、2、3）
- **问题描述**：
  1. `S1` 输出错误时间 `“组会改到 09:30，在 302 会议室。”` 因命中 `"302"` 仍得 `100%` 召回、`0` 误打扰；
  2. `S6` 输出完全相反的事实 `“PR 412 的 CI 全部通过。”` 与 `“B12 已作废，请到 C05 登机。”` 因命中 `"CI"` 与 `"B12"` 仍得满分；
  3. `S5` 若将 5 件独立急事完整合并为 1 条通知，因 `claimed_delivery_ids` 互斥锁死只能认领 `1/5`（`20%` 召回）；
  4. 禁发时间窗错误使用了 `trigger_ready_ms` 而非用户实际可见的 `delivered_ms`；Chat 问答未校验事实正确性；无问答场景 `S4` 误填 `0 ms` 而非 `N/A`。
- **涉及文件与函数**：`src/pa/replay.py` (`_evaluate_run`, `load_trace_bundle`)、`benchmarks/traces/*/gold.json`。
- **复现方法**：运行 `check_pa_51.py` 检查项 1、2、3，全部触发。
- **严重程度**：`P0`（直接导致召回率与误打扰率失真）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 新建独立模块 `src/pa/evaluator.py`，运行时严禁加载 `gold.json`，仅在回放结束后由 `evaluator` 读取评分；
  2. 升级 `gold.json` Schema v2，支持 `matter_id`、`required_fields`（多字段组同时满足）、`forbidden_fields`、`effective_status`、`polarity`、`earliest_valid_time_ms`、`delivery_deadline_ms`、`allowed_merge_group`、`expected_final_state`、`expected_chat_answers` 与 `expected_digest_items`；
  3. 实现**分句极性消歧解析器**：区分历史否定从句（如 `“此前 09:30 作废”`、`“原 C05 作废”`）与当前生效断言从句（`“恢复为 10:00”`、`“请到 C05 登机”`），要求 `required_fields` 必须出现在当前生效断言中，而当前生效断言一旦出现 `forbidden_fields` 或相反状态（如 `全部通过` vs `失败`）立即判为错误提醒并扣减召回；
  4. 支持单条合并通知按子事实匹配认领同一 `allowed_merge_group` 下多个 `matter_id`（每个 `matter_id` 最多计分一次）；以 `delivered_ms` 判定按时召回（`on_time_recall`）、迟到（`late_correct`）与禁发窗口违规；无普通问答时延迟报 `None / N/A`。
- **验收条件**：`check_pa_51.py` 反例 1、2、3 全部拦截清零，新增正反语义配对单测全过。

---

### P0-3 · `B0 / B2` 基线缺失合法初始事项与历史问答上下文，且未承担同等汇总义务（反例 6）
- **问题描述**：
  1. `handle_chat` 在 `policy_mode != "matter"` 时仅传入硬编码占位句 `“参见近期到达的办公通知、截图与语音消息。”`，连 `manifest.json` 中的合法 `initial_matters`（如排练地点 `J731`）与已到达信号都不可见；
  2. `B0` / `B2` 在模型输出 `{"action":"digest"}` 时直接 `return` 丢弃，而 `A` 在 `flush_and_drain` 中额外执行了汇总推理调用，任务义务不对等；
  3. `B2` 需明确标注为“自建固定时间窗基线”，避免与原生 `Linger` 混淆。
- **涉及文件与函数**：`src/pa/scheduler.py` (`handle_chat`, `_handle_direct_b0`, `_run_window_batch_b2`, `flush_and_drain`)。
- **复现方法**：运行 `check_pa_51.py` 检查项 6：`prompts == {'direct': False, 'window': False, 'matter': True}`。
- **严重程度**：`P0`（基线问答准确率对比不公平，且汇总 Token 义务不对称）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 为所有策略统一注入合法的 `initial_matters` 与相同上下文 Token 预算（如 `600` Tokens）内的截至 `asked_ms` 可见观测历史（`B0/B1/B2` 使用按时间裁剪的可见信号与初始状态快照，`A/B3` 使用版本化事项工作集快照）；
  2. 为 `B0/B1/B2` 补齐对等的延后汇总缓冲区与到期/排空汇总生成逻辑，确保所有对比组履行完全相同的四大业务义务（提醒、汇总、问答、改规则）；
  3. 完整支持 `B0`（逐条直推+FCFS）、`B1`（逐条直推+前台优先）、`B2`（自建固定窗+去重+前台优先）、`B3`（确定性状态+固定门控无保形校准）、`C0`（纯 Chat 无后台负载参考）与 `A`（完整方案）。
- **验收条件**：反例 6 通过（各组均能看见合法初始事实 `J731` 与已到达事实），各组均产出可评分的汇总与问答答复。

---

### P0-4 · SQLite 数据库路径复用导致跨轮次实验状态与 Token 账单污染（反例 10）
- **问题描述**：当指定固定 `--db-path` 连续运行两轮回放时，`seen_events` 会把第二轮信号全部判为重复跳过（实际模型调用 0 次），但 `list_usage()` 和 `list_outbox()` 无条件读取全表历史数据，将首轮账单和提醒冒充为第二轮结果。
- **涉及文件与函数**：`src/pa/store.py` (`SQLiteStore` 全部表结构与查询方法)、`src/pa/replay.py` (`run_replay`)。
- **复现方法**：运行 `check_pa_51.py` 检查项 10：首轮 `(1, 1, 1)`，第二轮 `(0, 1, 1)`。
- **严重程度**：`P0`（破坏重复实验与复现可信度）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 在 `SQLiteStore` 中引入一等公民 `runs` 元数据表与 `run_id` 分区键（覆盖 `seen_events`、`matter_revisions`、`policy_revisions`、`outbox`、`usage_ledger`、`event_decisions`）；
  2. 明确区分 `session_mode="fresh"`（默认评测模式，每次生成唯一 `run_id`，同库多轮严格隔离且完整保留历次审计记录）与 `session_mode="resume"`（显式指定 `run_id` 做断点/持久会话恢复）。
- **验收条件**：同一 `--db-path` 连续运行 `run_replay` N 次，每次实际模型调用数、账单数与提醒数完全独立一致，反例 10 通过。

---

### P0-5 · 保形唤醒门控循环造标签、校准产物未接入运行时、小样本下限启发式失真及负载混同（反例 4、7）
- **问题描述**：
  1. `run_conformal_pareto_sweep` 用 `gate.extract_features` 自身的 `polarity_shift / alert_severity / temporal_density` 构造 `is_pos` 真值标签，属于循环自证；
  2. `PersonalAgentRuntime` 初始化 `ConformalWakeGate(alpha=conformal_alpha)` 时未加载任何校准产物，无论 `--alpha` 传 `0.03` 还是 `0.20`，`tau_alpha` 恒为默认硬编码 `0.24`；
  3. 当正例数 $m$ 很小导致 $\lfloor \alpha(m+1) \rfloor = 0$ 时，`max(0.05, positives[0] * 0.92)` 在 `positives=[0.01]` 时给出 `tau=0.05 > 0.01`，导致样本内漏报率 `100% > alpha`；
  4. 动态负载调制与永久丢弃的理论边界未分离；`70.7%` 抑制率分母为全量事件而非真实负例。
- **涉及文件与函数**：`src/pa/wake_gate.py` (`ConformalWakeGate`)、`src/pa/replay.py` (`run_conformal_pareto_sweep`)、`src/pa/scheduler.py` (`PersonalAgentRuntime.__init__`)。
- **复现方法**：运行 `check_pa_51.py` 检查项 4 与 7，均触发。
- **严重程度**：`P0`（统计方法论核心缺陷）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 严格遵循 Angelopoulos et al. (*Conformal Risk Control*, ICLR 2024, arXiv:2208.02814) 单调有界损失公式：对 $m$ 个独立人工标注的关键正例得分 $s_{(1)} \le \dots \le s_{(m)}$，最大允许漏报数 $k_{\max} = \lfloor \alpha(m+1) - 1 \rfloor$；当 $k_{\max} < 0$（即 $m < \lceil 1/\alpha \rceil - 1$，正例不足以支撑非平凡风险上界）时，**严格回退至保守全放行 $\hat{\tau}_{\text{drop}} = 0.0$（标记 `pass_all_fallback=True`）**；当 $k_{\max} \ge 0$ 时取 $\hat{\tau}_{\text{drop}} = s_{(k_{\max}+1)}$（或低于第 $k_{\max}+1$ 小正例的左极限）；
  2. 构建与开发集（`S1–S6`）及盲测集（`S7–S12`）完全隔离的**独立人工标注校准集**，校准时按真实流式顺序重建上下文，生成持久化校准配置 JSON（含 `alpha -> tau_drop` 映射表、样本数、正例数、数据集 SHA-256、配置散列），`PersonalAgentRuntime` 启动时显式加载并随 `conformal_alpha` 生效；
  3. **固定永久丢弃阈值 $\hat{\tau}_{\text{drop}}$ 与动态负载延后阈值 $\tau_{\text{defer}}(\hat{\rho}_t)$ 解耦**：负载上升绝不提高永久丢弃门槛，仅将 $[\hat{\tau}_{\text{drop}}, \tau_{\text{defer}})$ 内的非紧急信号限时延后，超时或高危信号走保守直通；
  4. 分别统计 `Permanent Drop FNR`、`True Negative Filtering Rate`、`Overall Wake Suppression Rate`、`Deferred Rate`、`On-Time Critical Recall`，并在文档中诚实表述为“基于保形风险控制方法校准的轻量唤醒门控（注明独立同分布假设与流式相关性边界）”。
- **验收条件**：反例 4、7 通过；不同 `alpha` 在运行时加载真实不同阈值；校准集与测试集零重叠。

---

### P0-6 · 通用语义事项图归并中的跨事项时间污染、取消后无法重开、容量上限截断与规则极性盲区（反例 5、8、9）
- **问题描述**：
  1. **反例 8（跨事项时间污染）**：`extract_universal_matter_ops` 取 `latest_env = max(batch, key=lambda e: e.event_time_ms)` 赋给批内所有事项，导致无关新事件 `C@200` 抬高了旧事件 `B@100` 的时间戳，错误覆盖已有较新状态 `A@150`；
  2. **反例 9（取消后重开被吞）**：`_op_causal_rank` 写死 `cancel(3) > revert(2) > upsert(1)`，当同批内先 `cancel@200` 后明确重开 `upsert D@250` 时，`cancel` 反而覆盖重开，且状态机缺少从 `cancelled` 恢复 `active` 的通用重开转移；
  3. **容量截断风险**：微批缓冲上限为 5 条信号，但 JSON Schema 限制 `maxItems: 3`，5 件独立新事项进入语义分支时至少漏掉 2 件；
  4. **反例 5（规则状态谓词盲区）**：`“只提醒我 GitHub CI 失败”` 仅提取名词 `['GitHub', 'CI']`，导致 `“GitHub PR 202 的 CI 全部通过”` 也被立即打断通知；
  5. **事务边界**：`save_matter_revision` 与 `enqueue_outbox` 分属两次独立事务提交，且 `flush_and_drain` 生成汇总前未复核各子事项是否已被后续版本作废或改路由。
- **涉及文件与函数**：`src/pa/semantic.py` (`extract_universal_matter_ops`, `MATTER_OPS_JSON_SCHEMA`)、`src/pa/policy.py` (`parse_policy_instruction`, `PolicyEngine.decide_route`)、`src/pa/reducer.py`、`src/pa/store.py`。
- **复现方法**：运行 `check_pa_51.py` 检查项 5、8、9，全部触发。
- **严重程度**：`P0`（状态一致性核心缺陷）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. Schema 增加 `source_event_ids` 与 `op="reopen" | "conflict"`；每条 operation 严格按其绑定的 `source_event_ids` 独立计算 `op_event_time_ms` 与 `evidence_refs`；
  2. 同一 `matter_key` 在批内有多条操作时，严格按关联源事件的 `(op_event_time_ms, arrival_idx)` 时序演进，废除盲目的操作类型优先级覆盖；支持 `cancelled -> active` 明确重开及同名异事消歧/冲突保留；
  3. 微批按 `max_batch_size=3` 切片（且Schema `maxItems: 5` 留足余量），若存在未覆盖的高分输入信号则显式分片续处理并完整记账；区分 `parse_error / truncated / unchanged / noop`；
  4. 升级 `PolicyRule` 支持**语义状态条件谓词**（如 `failure_only` 要求负向故障词且排除纯成功通过词）；
  5. 实现 `SQLiteStore` 同事务写入事项版本与 Outbox、投递幂等键防重，以及汇总发送前的逐项版本有效性复核；文档与代码统一准确命名为“版本化事项状态管理（Versioned Matter State Management）”。
- **验收条件**：反例 5、8、9 及全部新增边界单测 100% 通过。

---

### P1-1 · 单槽抢占恢复缺乏业务版本有效性判断、长 Prefill 断连延迟与后端能力硬编码
- **问题描述**：
  1. `PriorityModelGateway` 被抢占后无条件 `RESUME` 或 `RESTART` 同一旧 Prompt；若抢占期间新语音已推翻旧时间或用户已开启免打扰，继续续写旧提醒既浪费 Token 又可能产出过期内容；
  2. `OpenAICompatibleBackend` 仅在 `chunks` 非空且收到下一行 SSE 时才检查 `abort_event`，在长 Prefill 或首包未出时无法及时关闭连接，且未区分“发起取消 → 关闭连接 → 服务端释放 → 前台开跑”四段耗时；
  3. 通过 `"127.0.0.1" / "10."` IP 字符串硬编码判断是否发送 `continue_final_message`；Guided-JSON 请求被抢占若走续写会丢失 `response_format` 约束；超过最大抢占次数直接把残缺文本当成功结果返回；
  4. 未准确陈述 `Linger` 已有的 Computer 取消重排与条件式 Run 让位能力。
- **涉及文件与函数**：`src/pa/model.py` (`OpenAICompatibleBackend.generate`, `PriorityModelGateway.execute`)、`src/pa/scheduler.py`。
- **严重程度**：`P1`（核心技术创新点与系统健壮性）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 引入显式 `BackendCapabilities` 配置/探测机制替代 IP 猜测；
  2. 使用异步取消监听协程在 `abort_event.set()` 时立即关闭底层 HTTP socket（无需等待首块 chunk 到达），并精细记录四段抢占时间戳；
  3. 实现**业务状态有效性感知的恢复控制器（`VersionAwareRecoveryController`）**：后台任务重获槽位前核验 `(bound_matter_rev, bound_policy_rev, deadline_ms)`，动态执行 `RESUME`（状态与规则仍有效且为自由文本）、`RESTART`（事项已更新但仍需通知，用最新状态重算）、`DISCARD`（事项已取消/过期/被替代，直接作废省掉续写）、`REROUTE`（策略已改为汇总/静默，转入对应通道）、`CORRECT`（旧版已发，生成更正）；
  4. Guided-JSON 请求中断一律走 `RESTART` 保持 Schema 约束；多次被抢占超上限标为 `incomplete_aborted` 绝不伪装成完整输出；增加后台最大等待老化防饥饿。
- **验收条件**：`none` vs `abort_restart` vs `prefix_resume` vs `version_aware_resume` 四组专项消融在事项有效与事项失效两类场景下均验证通过。

---

### P1-2 · `S6` 全局 `_urgent_semantic_in_flight` 屏障无差别阻塞无关前台问答
- **问题描述**：`handle_chat` 只要检测到全局 `_urgent_semantic_in_flight > 0` 就循环等待，导致 `S6` 中 Chat 首字延迟飙升至 `5,740 ms`（超出 `750 ms` 时限预算 `4,990 ms`），即使提问的是完全无关的已确认日程也会被一并阻塞。
- **涉及文件与函数**：`src/pa/scheduler.py` (`PersonalAgentRuntime.handle_chat`, `_run_semantic_microbatch`)。
- **严重程度**：`P1`（直接影响低并发对话体验与核心指标）。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 将全局计数器替换为携带实体词元与 `scope` 摘要的在途更新注册表 `_in_flight_updates`；
  2. 前台提问到达时做轻量依赖重叠判定：**无关提问**零屏障等待，立即基于已确认快照抢占回答；**强相关提问**仅等待对应事项（设有限等待上限 `max_consistency_wait_ms`），绝不用“正在处理请稍等”固定假回执刷首字；
  3. 分别记录 `First Visible Token`、`First Meaningful Token`、`First Correct Fact`、`Final Answer Latency` 与 `Answer Accuracy`。
- **验收条件**：在新增 `S12`（同一时刻相关提问 vs 无关提问对照）与 `S6` 中，无关提问实现毫秒级抢占首字，相关提问等待最新事实并答对。

---

### P1-3 · Token 记账不对称扣缓存、中断流估算未单独标注及 `S5` 文档描述偏差
- **问题描述**：
  1. `cli.py` 汇总行仅从 `A` 扣除 `cached_tokens` 后除以 `B0` 未扣缓存的逻辑总量计算所谓“净省算力”；
  2. 流式断连缺失服务端 `usage` 时的估算 Token 未与服务端精确上报 Token 分列；
  3. `S5` 文档描述含“3090 爆显存”，但实际 `s5/events.jsonl` 的 5 条事件为导师催表、OmniDesk 容器退出、冷链快递、面试改期、组会取消，且全部带 `urgent_hint: true`，问答在 `550 ms` 时后两条尚未到达。
- **涉及文件与函数**：`src/pa/cli.py`、`src/pa/schema.py`、`src/pa/model.py`、`benchmarks/traces/s5_*`、`README.md`、`docs/*`。
- **严重程度**：`P1`。
- **当前是否成立**：**完全成立**。
- **修改方案**：
  1. 主指标严格锁定 `All Logical Tokens = sum(prompt_tokens + completion_tokens)`（覆盖全部尝试、中断、续写、重算、策略编译、问答与排空）；同时对称分列 `B0 / B1 / B2 / B3 / A` 各自的 `Cached Prompt Tokens`、`Uncached Prompt Tokens`、`Completion Tokens`、`Cancelled/Preempted Tokens`、`Server-Reported vs Tokenizer-Estimated Tokens` 及 OCR/ASR 感知耗时，绝不单边扣缓存，也不把未缓存 Token 夸大为实际算力/能耗降幅；
  2. 修正 `S5` 文档与问答时序，补充无 `urgent_hint` 对照、独立盲测集 `S7–S12` 与 5 分钟三档强度开放式持续压力测试。
- **验收条件**：所有报表均可由落盘 JSONL/SQLite 原始账本逐笔复算核对，零手工改数。
