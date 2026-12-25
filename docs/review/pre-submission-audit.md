# 报名前第二轮独立复核与源码/数据审计台账（`pre-submission-audit.md`）

本文档对照第二轮外部评审清单（《魔搭 5.1 第二轮复核与提交前清单》），在冻结历史基准 `v2.0-frozen`（`aaf6132`，对应实验锁定代码 `v2.0-exp-code` / `3f160f0`）后，直接基于原始运行日志 `artifacts/experiments/qwen35_9b_*` 与生产源码逐项核查 **12 项实验统计口径问题**与 **4 项运行时代码正确性/评测泄漏问题**，记录是否成立、原始证据、影响范围、修复方案及复验结果。

---

## 一、实验数据与统计口径逐项核查（Section 2.1 · 共 12 项）

| 序号 | 核查项 | 是否存在口径/表述问题 | 源码与原始日志证据 | 实际影响 | 修复方式与修订口径 |
|---:|---|---|---|---|---|
| **1** | **940 轮真机实验的真实组成与完整性** | **数据完整，但需写清组成防误解** | 核验 `artifacts/experiments/qwen35_9b_*`：单槽主实验 `216` 轮（`S1–S12` × 6 方法 × 3 种子）+ 双槽主实验 `216` 轮 + 单槽 16 变体消融 `192` 轮（`S1–S12` × 16 × 1 种子）+ 参数化 `72` 轮（24 轨迹 × 3 方法）+ 抢占微基准 `232` 次（短提示词 160 + `>528-token` 长提示词 72）+ 压测 `12` 轮（`smoke_60s/light/near_saturated/overloaded` × 3 方法）= **`940` 次真实运行/试验**，`mock_simulated_tokens = 0`，全部锁定 `git_commit = 3f160f0`。 | 若笼统简称“940 轮真机实验”，易被误读为“940 个独立样本”或“940 次主实验”。 | 在 `README.md`、报告与提案中统一拆列各套件次数，明确主实验为单/双槽各 `216` 次（每方法 `36` 次）。 |
| **2** | **120 条轨迹的分类与实际参与计分数量** | **存在表述混淆（已修正）** | 全仓含 `121` 个轨迹目录，其中 `counted_in_suite=True` 共 **`120` 条已构建轨迹**（`6` 开发 `S1–S6` + `6` 独立校准 `C1–C6` + `6` 盲测 `S7–S12` + `96` 参数化 `p001..p096` + `6` 压测流，另 `1` 条 `golden_meeting_storm` 冒烟轨迹不计入）。其中 `C1–C6`（216 事件）仅用于离线门控阈值校准；`v2` 实际进入大模型在线回放计分的为 **`40` 条轨迹**（`6` 开发 + `6` 盲测 + `24` 参数化 + `4` 压测，`stress_*_rep2` 两条副本与其余 `72` 条参数化轨迹尚未跑真机）；且 `stress` 6 条为纯 `.jsonl` 结构化流（无 `.png/.wav`）。 | 旧表述“120 条正式计分三模态轨迹”容易让评审误以为 120 条均完成了三模态真机计分。 | 严格区分“已构建轨迹（120 条，其中 114 条含真实 PNG+WAV 三模态媒体、6 条为压测消息流）”“离线校准轨迹（6 条）”与“本轮真机在线计分轨迹（40 条）”。 |
| **3** | **参数化集为何是 96 条而非全交叉 192 条** | **文档未写明半部分析绑定关系（已补齐）** | 扫描 `benchmarks/parametric/p001..p096/manifest.json`：`12` 个模板族 × `4` 档冗余度（`0%/35%/70%/90%`）× `2` 种状态轨迹（`ABA` 恢复原值 / `ABC` 保持新值）= **`96` 条**。`polarity`（`positive / negative`）并非再乘 2 的独立全交叉维度，而是与 `(template_family, redundancy_pct)` 按奇偶交替绑定（半部分析设计）。 | 按文档列出的 4 个因素直接相乘会得出 `12×2×2×4=192`，与实际 `96` 不符。 | 在协议与最终报告中给出 `manifest` 真实因子绑定表，明确 `polarity` 按冗余档位交替配对。 |
| **4** | **实际运行的 24 条参数化轨迹抽样规则与代表性** | **发现极性同奇偶抽样偏差（重要发现）** | `qwen35_9b_c1_parametric_24` 按 `tier = fam_idx % 4; base = fam_idx*8 + tier*2 + 1` 抽取了 12 个模板族各 1 对 `(ABA, ABC)`（名单：`p001,p002,p011,p012,p021,p022,p031,p032,p033,p034,p043,p044,p053,p054,p063,p064,p065,p066,p075,p076,p085,p086,p095,p096`）。虽然模板族（12 族各 2 条）、冗余度（四档各 6 条）与 `ABA/ABC`（各 12 条）完全均衡，但因 `fam_idx` 与 `tier` 同奇偶，**抽出的 24 条全部落在了 `polarity = positive` 子集（`positive=24, negative=0`）**。 | `78.50%` 仅代表 96 条中 24 条正向极性分层子集的表现，不能宣称为全部 96 条或负向极性子集结论。 | 完整公开 24 条名单、选取公式及 `positive=24` 的极性覆盖局限，严禁把 `78.50%` 写成全部 96 条的结果。 |
| **5** | **问答上下文预算是 600 还是 900 Token** | **文档笔误真实存在（运行时统一为 `600`）** | 检查 `src/pa/scheduler.py:104`（`max_context_tokens: int = 600`）、`src/pa/cli.py:86`（`default=600`）及全部 `raw_runs.jsonl` 内嵌 `metadata.config.max_context_tokens`：**所有已运行实验 100% 为 `600`**，不存在不同运行混用 600 与 900 的情况。服务端实测 `chat_qa` `prompt_tokens`（含系统提示词与问题）：无状态基线 `B0/B1/B2/C0` 为 `292~532`（中位数 `418`），有状态方法 `B3/A` 为 `137~413`（中位数 `253~266`）。 | 运行数据完全一致无需拆组，但第二轮文档误写为 `900-token` 会造成代码与文档矛盾。 | 全部文档统一修正为真实的 `max_context_tokens = 600`，并补充服务端实测 `chat_qa` 输入长度区间。 |
| **6** | **各基线输入、上下文与输出预算一致性** | **整体一致（透明披露各用途 `max_tokens`）** | 六组基线共享同一 `preloaded_bundle` 感知结果、`initial_matters`、`max_context_tokens=600`、`chat_qa` `max_tokens=220`、`digest` `max_tokens=128`。信号侧按机制各自自然形态设置：`signal_direct=110`、`signal_batch=160`、`signal_matter=96`、`semantic_extract=1024`（`v2.1` 收紧为 `min(420, 140+95*len(batch))`）。 | 前台问答与到期汇总预算完全对称；`v2` 中 `semantic_extract=1024` 过大反而令 `A` 在异常时吃亏。 | 在实验报告中完整列出各 `purpose` 的输入与 `max_tokens` 上限。 |
| **7** | **TTFT 统计口径（总体中位数 vs 轨迹中位数均值）** | **存在口径混称风险（已双列并拆组）** | `S1–S12` 中 `S4` 无问答（仅策略更新），故有效问答轨迹为 `11` 条/种子（3 种子共 `33` 个轨迹中位数、合计 `66` 轮问答）。单槽 `c=1` 下：① **各轨迹 TTFT P50 的均值（`n=33`）**：`B0 = 8,724.6 ms`、`B3 = 3,421.3 ms`、`A = 3,505.6 ms`（差 `-5,219.0 ms`）；② **66 轮问答合并总体分布**：`B0` P50 `8,078.5 ms` / P95 `24,194.2 ms`，`A` P50 `3,841.5 ms` / P95 `5,941.5 ms`。此外在 `overloaded` 压测（15 轮非策略问答：8 轮无关 + 7 轮关联）中，总体中位数落在快组（`272 ms`），掩盖了关联组的 `5.1~5.2s` 等待。 | 若把 `3,505.6 ms` 简写为总体 P50，或仅报压测总体 P50 `272 ms`，会产生统计误导。 | 所有表格明确标注“轨迹 TTFT 中位数的均值（n=33）”与“合并逐轮 P50 / P95（n=66）”，并在压测中将无关问答与关联问答分列展示。 |
| **8** | **召回率、问答准确率、汇总召回率及按用途 Token 拆分** | **计算准确，需明确宏平均定义与尝试状态非加和性** | 核验 `evaluator.py` 与 `raw_runs.jsonl`：各率均为非空分母轨迹上的宏平均（`critical_recall/on_time` 在 `n=36` 轮上求均值；`chat_accuracy` 排除 `S4` 在 `n=33` 轮上求均值；`digest_recall` 排除无汇总义务的 `S1/S3/S5/S8/S12` 在 `n=21` 轮上求均值）。单槽 `A` 总 Token `58,699` 按**互斥用途**拆分为：`signal_matter=19,746 (111次)` + `semantic_extract=14,260 (27次)` + `chat_qa=18,486 (66次)` + `digest=6,207 (21次)` = `58,699`；而 `preempted=7,419`、`restart=6,796`、`resume=1,468` 为**执行状态/恢复标签子集**（其中中断流本地估算 `7,419` 占 `12.64%`），不可与用途重复相加。 | 防止读者将 `preempted/restart` 与用途 Token 二次累加，并明确无分母轨迹 `N/A` 处理。 | 在总表中将“按用途互斥拆分”与“按抢占/估算状态标签占比”分栏展示，并注明各指标有效样本数 `n`。 |
| **9** | **Prefix Cache 字段缺失被写成 `0` 命中** | **真实存在（已修正为 `N/A`）** | `Qwen3.5-9B` 在 `vLLM 0.26.0` 中启用实验性 Mamba `align` 模式（块大小 `528 tokens`），流式 SSE 末尾 `usage` 未返回 `prompt_tokens_details.cached_tokens`，客户端 `int(details.get("cached_tokens") or 0)` 将缺失记为 `0`，而服务端日志在长提示词抢占试验中打印聚合 `Prefix cache hit rate: 20.2%`（主实验约 `3.3%`）。 | 把客户端未收到字段写成“`Cached = 0`”会误导读者认为服务端完全未发生缓存命中。 | 表格中客户端逐请求缓存列统一改标为 `N/A（SSE 未回填）`，单独说明引擎日志观测到的聚合命中率及其对应实验范围。 |
| **10** | **Bootstrap 置信区间对重复种子与模板族相关性的处理** | **主实验簇级处理正确；参数化集需说明簇单位** | `scripts/run_v2_experiments.py:paired_bootstrap` 将同一 `unit = pair_id or trace_id` 的 3 个随机种子捆绑为同一重采样簇（`S1–S12` 共 12 个独立轨迹簇，不把 36 次运行当 36 个独立样本）；参数化 24 轨迹以 `pair_id`（12 个配对簇，每族恰好 1 对，因此 `pair_id` 与 `template_family` 一一对应）在 4 个冗余层内分层重采样。 | 若未来运行全部 96 条参数化轨迹（每族 4 对），按 `pair_id` 重采样会忽略同模板族内 4 对之间的相关性。 | 文档中明确写出分层变量与簇单位（主实验 12 轨迹簇、参数化 24 轨迹为 12 模板族配对簇），并在脚本中支持按 `template_family` 聚簇。 |
| **11** | **消融实验中的百分比、百分点与未定义星号** | **真实存在（已全面规范化）** | 原 `ablation-results.md` 将召回率从 `79.31%` 降至 `60.97%` 写作 `(-18.33%)`（实为 **-18.34 个百分点 `pp`**，与相对变化 `%` 混用），且使用未声明多重比较校正的 `*` 星号，同时需区分单轮消融（12 轨迹 `FP=1`）与三轮主实验（36 轮累计 `FP=3`）。 | 混淆相对百分比与百分点（pp），且未校正多重比较时不宜用显著性星号。 | 删去全部未定义 `*` 号，直接给出配对差值与 95% Bootstrap 区间；比率差值统一标明 **“个百分点（pp）”**，Token 变化标明 **“相对变化（%）”**。 |
| **12** | **原始日志、报告与报名提案数值一致性** | **已逐项交叉复算对齐** | 经脚本从原始 JSONL 全量复算：主实验 Token（`151,467 / 44,599 / 58,699`）、降幅（`61.25% / 90.59%`）、召回（`97.22% / 77.64%` vs `B3` `93.52% / 85.56%`）、误打扰（`63 / 6 / 3`）完全一致；唯一不一致处为上文第 5 项问答上下文预算笔误（`900` → `600`）及字符计数口径。 | 修正第 5 项与第 9/11 项表述后，日志、报告、README 与报名正文实现 100% 闭环一致。 | 保留自动复算校验脚本作为发布前门禁。 |

---

## 二、运行时代码正确性与评测泄漏核查（Section 2.2 · 共 4 项）

### 2.2.A `turn.related_matters` 与 `turn.query_kind` 的信息来源核查
- **是否真实存在**：**真实存在（评测集辅助字段泄漏进运行时调度分支）**。
- **源码与数据证据**：
  1. 扫描 `benchmarks/*/*/chat.jsonl` 发现共有 **179 轮对话**（覆盖 `S7–S12`、`parametric` 与 `stress`）携带了评测文件手工标注的 `"related_matters": ["matter_B"]`、`["clinic"]`、`["repair"]` 及 `"query_kind": "dependent" | "independent" | "policy"`；
  2. `src/pa/scheduler.py:447-454` 在 `_wait_dependencies()` 中执行了 `tokens = _entities(turn.text) | {k.lower() for k in turn.related_matters}` 及 `or scope in turn.related_matters`；第 `486` 行执行了 `if turn.query_kind == "policy" or looks_like_policy_instruction(turn.text):`。
- **实际影响**：真实线上用户在聊天框提问时只会输入自然语言 `turn.text`，不可能附带内部 `matter_key` 列表或 `query_kind` 标签。虽然核查确认 `looks_like_policy_instruction(turn.text)` 在全部 120 条轨迹上与策略指令 100% 一致，且大多数问题文本自身已包含实体词（如 `G206`、`眼科`、`车证`），但运行时依赖 `turn.related_matters` 违反了严格的在线可获得性边界。
- **修复方式**：在 `PersonalAgentRuntime` 中**彻底移除对 `turn.related_matters` 与 `turn.query_kind` 的一切运行时读取与分支判断**，仅根据用户自然语言 `turn.text`（词面二元词、字母数字编号及 `match_tracked_matter` 匹配）推断依赖与策略指令，并新增防泄漏回归单测与 `S12` / 压测真机复验。

### 2.2.B 关联问题约 `5.1–5.2 秒` 等待的根因分析
- **是否真实存在**：**真实存在（触碰 `max_wait_s = 5.0s` 硬上限，且存在两处工程缺陷）**。
- **源码与日志证据**：
  1. **缺陷一（误等已完成状态更新的通知润色任务）**：在 `src/pa/scheduler.py:425` 中，`self.reducer.apply(env)` **已经将最新事项状态同步写入 `self.reducer.matters`**，随后 `_route()` 调用 `self._spawn(self._settle_and_dispatch_matter(key), tokens if delta.urgent else None, delta.scope)`，把仅负责“等待 650ms 防抖并调用模型生成通知文案”的后台任务也注册进了 `_in_flight_batches`！这导致 `S5`（`run-41edb768e92d`，单槽和双槽均等待 `5,002 ms`）等场景中，事项明明早已更新完毕，前台问答却在网关外白等了 `5.0 秒` 通知文案生成直至超时！
  2. **缺陷二（真实等待 Stage-B 提取时缺乏优先级继承与超时旧状态保护）**：当相关信号确实仍在 `_semantic_buffer` 或 Stage-B `_run_semantic_microbatch`（`lane="background"`）中排队时，前台问答在网关外阻塞等待 `done.wait()`，而网关并不知道前台正在等待该 Stage-B 请求，导致其在 `overloaded` 压测中被排在其他普通后台任务之后直至撞上 `5.0s` 超时上限；且超时后旧代码未标记 `dependency_timed_out`，直接读取旧快照作答而未提示最新更新仍在处理中。
- **修复方式**：
  1. `_in_flight_batches` **仅跟踪真正会修改事项状态的异步语义提取批次**（不再跟踪状态已落盘的 `_settle_and_dispatch_matter` 通知润色任务）；
  2. 前台问答命中 `_semantic_buffer` 时立即触发提取，并向 `PriorityModelGateway` 提升被依赖 Stage-B 请求的排队优先级（优先级继承），消除优先级反转；
  3. 若等待仍超 `max_wait_s`，记录 `dependency_timed_out = True` 并在问答上下文中显式注入“相关最新信号仍在后台核实中，严禁将旧快照断言为最新终态”的保护提示；
  4. 在 `ChatResponseRecord` 中新增 `inferred_dependent`、`wait_started_ms`、`wait_ended_ms`、`dependency_timed_out`、`snapshot_matter_revs` 完整观测字段。

### 2.2.C 五动作恢复控制器的 `deadline_ms` 处理核查
- **是否真实存在**：**真实存在（存在 `recovery_validator` 时跳过了硬过期分支）**。
- **源码证据**：`src/pa/model.py:411-415` 写为 `if mode == "version_aware_resume" and req.recovery_validator is not None: decision = req.recovery_validator(...) elif mode == "version_aware_resume" and req.deadline_ms is not None and now_ms > req.deadline_ms: return DISCARD`。由于 `scheduler.py` 为业务请求挂载了 `recovery_validator`，`elif` 分支被短路。
- **修复方式**：明确区分**硬过期时间 `hard_expires_at_ms`**（事项本身已过有效期或彻底失效，即使挂载 `recovery_validator` 也必须在恢复前优先核验并 `DISCARD`）与**软提醒目标时限 `deadline_ms`**（仅用于 Least-Slack 排队优先级排序；若因让位前台对话而略微迟到，但事项仍有效、未取消且未硬过期，仍具有告知用户的业务价值，恢复控制器应继续 `RESUME / RESTART` 而非一刀切丢弃）。

### 2.2.D `light` 压测 `113.9 秒` 排空异常与后台饥饿根因分析
- **是否真实存在**：**真实存在（由 Guided-JSON `1024-token` 失控生成 + 抢占后排队时间戳重置共同触发活锁）**。
- **逐请求日志铁证**（`artifacts/experiments/qwen35_9b_c1_stress_5min/stress_light.jsonl`）：
  1. 在 `stress_light` 中，单条非关注信号触发的 `sem-0047`（`295,379 → 337,548 ms`，耗时 **`42.17s`**，`completion_tokens = 1024`）与 `sem-0027` 第 4 次尝试（`366,911 → 408,573 ms`，耗时 **`41.66s`**，`completion_tokens = 1024`）触达了 `extract_universal_matter_ops` 设定的 `max_tokens = 1024` 上限（正常 1~3 条信号的 JSON 提取仅需 `110~220` Tokens）。
  2. 由于单次失控耗时 `42s` 超过了前台问答约 `35s` 的到达间隔，且 Guided-JSON 无法前缀续写、每次被抢占都必须从第 0 个 Token `RESTART`，加上 `PriorityModelGateway.execute` 在被抢占重试调用 `_acquire` 时使用了当前时刻 `self._now_ms_fn()` 重置了 `enqueued_ms`（导致累计等待老化清零、反饥饿保护失效），使得 `sem-0007`（累计占槽 `105.0s` 后 `incomplete_aborted`）与 `sem-0027`（4 次尝试累计占槽 `119.7s`）两项任务就吞噬了 `224.7 秒` 单槽时间，直接把排空拖延至 `413,886 ms`（`drain_ms = 113,887 ms`）并制造了 `26` 次后台饥饿！
- **修复方式**（纯工程缺陷修复，不缩短压测时长、不丢弃后台工作）：
  1. `PriorityModelGateway` 在请求被抢占后重入队时保留首次提交时刻 `now_0` 作为 `enqueued_ms`，确保反饥饿老化计时单调累加；
  2. 为 `MATTER_OPS_JSON_SCHEMA` 各字符串/数组字段补充合理长度上界，并将单次微批（1~4 条信号）的 `max_tokens` 从 `1024` 收紧为 `min(420, 140 + 95 * len(batch))`；
  3. 在此基础上叠加第三阶段的 **策略预路由（`PolicyPreRouter`）**，从源头避免免打扰期间明确无关的普通资讯进入 Stage-B。

---

## 三、修复后自动化验证与 98 轮真机配对复验结果汇总（`v2.1-preview` · `2955fa8`）

1. **自动化单元与反例回归门禁（100% 通过）**：
   - 全量 `pytest`：**`195 passed`**（新增 37 项覆盖策略预路由 10 类边界反例、在线无泄漏依赖推断、超时不确定性提示注入、网关优先级继承、`hard_expires_at_ms` 恢复分支及反饥饿老化时间戳保留）；
   - 外部诊断脚本 `uv run python scripts/check_pa_51.py .` 与 `uv run python scripts/verify_counterexamples.py`：**触发 `0` 项**。
2. **单卡 RTX 3090 + `Qwen/Qwen3.5-9B`（`vLLM 0.26.0` 单槽）98 轮真机复验结果**（原始日志：`artifacts/experiments/qwen35_9b_v21_preroute_eval/`，详见 [../experiments/policy-prerouting-ablation.md](../experiments/policy-prerouting-ablation.md)）：
   - **2.2.A 在线无泄漏依赖推断（`S12` 3 种子复验）**：彻底移除 `turn.related_matters / query_kind` 读取后，`inferred_dependent` 对无关提问（`[False, False, False]`，等待 `0.0 ms`，首字均值 `125.3 ms`）与关联提问（`[True, True, True]`，读取 `rev=4` 最新 `14A` 检票口，首字均值 `889.0 ms`）分类准确率 **100%**；
   - **2.2.B 消除假性 5 秒依赖等待**：不再将通知润色任务放入 `_in_flight_batches` 后，`S1–S12` 合并 66 轮问答总体 TTFT P50 从 `3,841.5 ms` 降至 **`241.0 ms` (`A-fix`) / `747.5 ms` (`A-preroute`)**，三档五分钟压测共 35 轮问答全部在 **`160~289 ms`** 内响应（`0` 次 5 秒超时）；同时如实披露单槽立即抢占长回答导致 `S5/S6/S9` 紧迫通知越过 `4~6s` 截止线的物理权衡（最终召回仍为 `95.37%~96.76%`，按时召回为 `60.65%~62.04%`）；
   - **2.2.D & 第三阶段策略预路由（五分钟压测 + 正负双极性参数化集 + `S1–S12`）**：
     - `light` 压测排空时间从 **`113,887 ms` 降至 `5,847 ms` (`A-fix`) / `5,634 ms` (`A-preroute`)**；
     - `A-preroute` 在 `light / near_saturated / overloaded` 三档五分钟压测中将 Stage-B 调用从 **`32 / 43 / 54` 次降至 `1 / 3 / 3` 次**（错误预路由 **`0` 次**），逻辑 Token 较 `A-fix` 再降 **`74.4% / 69.3% / 69.4%`**（相对 `B0` 降幅达 **`66.9% / 71.9% / 78.1%`**），**后台任务饥饿全部清零（`2~27 → 0` 次）**；
     - 在 8 条正负双极性均衡参数化轨迹上将 Stage-B 从 `20` 次降至 `0` 次，逻辑 Token 较 `A-fix` 再降 **`30.32%`**（正负极性子集均为 `7,070` Tokens）；在 `S1–S12` 三种子 36 轮配对上较 `A-fix` 净省 **`5.22%`**（95% CI `[+0.68%, +11.45%]`，相对 `B0` 总降幅升至 **`62.16%`**，`S2` 单场景按时召回从 `0%` 升至 **`100%`**、Token 较 `A-fix` 降 **`37.2%`**）。
