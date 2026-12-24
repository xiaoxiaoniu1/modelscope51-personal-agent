# ModelScope AI 公开赛 2027 · 课题 5.1 第二轮完整成果与提案汇总（供 GPT 独立交叉评审）

> **文档说明**：本文档完全独立可读，汇总了对第一轮 GPT 源码审计与 10 项离线反例（针对提交 `1132ea8`）的逐项核查结论、工程重构代码片段、防泄漏 120 轨迹数据集设计、在单卡 **NVIDIA GeForce RTX 3090（24 GB）+ `Qwen/Qwen3.5-9B` + `vLLM 0.26.0`** 上重新完成的 **940 轮真机实验原始数据**、尚未解决的失败案例，以及据此修订的最终报名表提案，供第二轮严格交叉审查。

---

## 1. 最终报名表提案（三种字数版本）

报名表题目：**“为什么选择这个课题？以及你的初步提案”**

### 1.1 推荐直接提交版（正文约 740 字，严格控制在 600–800 字区间）

【为什么选择这个课题】
我本科毕业于南京农业大学统计学专业，现为北京邮电大学人工智能硕士在读（单人参赛，GitHub: https://github.com/xiaoxiaoniu1）。在独立开发个人效率与信息流开源项目 OmniDesk、PulseFeed 时，我深刻体会到消费级硬件部署常驻 Agent 的核心矛盾：单张 24GB RTX 3090 运行 Qwen3.5-9B 时显存占用近 22GB，仅能支撑 concurrency=1~2；一旦消息、截图与语音高频涌入，既推高 Token 成本，又造成对话排队与过期误报。统计学训练使我习惯用独立校准集与配对置信区间约束风险边界，非常契合本课题的工程与研究要求。

【初步提案】
研读 Linger（已具备后台停止确认、重入队、槽位保留与 EventSettle）和 PolyStrata（条件式解码时间片调度）后，我将方案围绕统一问题组织：当低并发 Agent 正在执行后台推理时，用户对话、新事件和规则变化同时到达，系统应如何决定哪些事件值得唤醒模型、哪些状态需要更新，以及已中断的后台任务应该续写、重算还是作废？具体包含三项机制：
1. 风险校准的轻量唤醒门控：提取通用结构与事项图特征，基于隔离的人工标注校准集确定固定丢弃阈值（正例不足时保守全放行），并与实时负载延后阈值解耦，兼顾附和过滤与关键召回。
2. 跨模态版本化事项状态与动态策略管理：融合文本、截图 OCR（含低置信度 2.2x ROI 重验）与本地 whisper.cpp 语音，按事项独立维护事件时间防乱序回滚，支持取消重开、同名消歧、语义极性规则（如仅 CI 失败提醒）与 Outbox 投递前复核。
3. 业务状态有效性感知的低并发调度与缓存恢复：支持 Prefill 与解码流中断及按事项依赖的非阻塞问答；重获槽位前核验事项与规则版本，动态分流 RESUME、RESTART、DISCARD、REROUTE 或 CORRECT。

【预研基础与计划】已完成 Python 原型、120 轨迹三模态集及单卡 3090+Qwen3.5-9B 共 940 轮真机实验：S1+S8 高频洪峰逻辑 Token 降幅 90.6%，含零冗余反例与盲测的 S1-S12 全集（单槽 216 轮）降幅 61.3%（优于自建固定窗口基线的 45.3%）、关键召回 97.2%、对话首字延迟缩短 5.2s；事项失效时恢复机制较盲目续写省 52.5%~71.4% Token。实测也发现 Qwen3.5-9B 混合架构 528-token 缓存页限制短提示词缓存命中，且五分钟压测下存在后台提取排队问题。开题后将完成策略前置下沉、llama.cpp/PolyStrata 端侧横向评测与真实桌面常驻接入。

### 1.2 精简版（约 310 字）与详细版（约 1,130 字）
仓库内已同步保存三套完整版本于 `docs/proposal/registration-proposal.md`（正文严格校准为精简版约 310 字、推荐版约 740 字、详细版约 1,130 字），均严格规避了“严格保证 2% 漏报率”“100% 泛化”“零真值泄漏”“零浪费断点续生”“无损续写”“瞬时释放 GPU”“全场景稳定达到 80%”“永不阻塞”“零误打扰”等一切未经充分证明的宣传性表述。

---

## 2. 最新 Git 提交与本地分支状态

- **开源仓库地址**：`https://github.com/xiaoxiaoniu1/modelscope51-personal-agent`
- **原始保留分支**：`main` 保持在第一轮被审查提交 `1132ea8` 不动，旧版 `Qwen3-4B` 实验报告完整归档于 `docs/experiments/archive/experiment-log-1132ea8.md`。
- **当前工作分支**：`fix/audit-v2-hardening`（仅完成本地提交，未自动推送远端）。
  - `af5e050`：建立 `AGENTS.md` 防泄漏工程契约、完成第一轮 16 项代码审计报告 `docs/review/pre-fix-audit.md`、归档旧版实验、实现 Gold Schema v2 独立评分器 `src/pa/evaluator.py` 与 `run_id` 分区隔离存储 `src/pa/store.py`。
  - `e8f2665` & `276e87d`：消除生产提示词与 Whisper 提示词泄漏、重构独立校准 CRC 唤醒门控、逐操作 `source_event_ids` 与按事项独立水位线归约、剥离 `src/pa/mock_backend.py`、实现异步 socket 中断与五动作 `VersionAwareRecoveryController`、扩建 120 轨迹五分片评测集。
  - `ca5fe55`、`f52fae0`、`42d9d45`、`3f160f0`：对齐六基线对称问答上下文与汇总义务、修复占位 `matter_key` 碰撞与对称问答生成预算（`max_tokens=220`）。**全部 940 轮真机 GPU 实验均锁定在源码哈希 `3f160f0330c901a0ec7c53da19761d5e8408eac7` 上执行，测试后未改动任何 `src/pa/*.py` 生产代码**。

---

## 3. 第一轮 GPT 审查意见逐项核查与处理台账

经独立源码审计与复现测试，GPT 在第一轮针对 `1132ea8` 指出的核心问题**全部成立**（仅对部分机制的理论上限表述按真实能力降级定名）。逐项修复与验证如下：

| 编号 | 第一轮 GPT 指出的问题 | 审计判定 | 修复模块与核心措施 | 验收与复测证据 |
|---|---|---|---|---|
| **P0-1** | `semantic.py` 系统提示词直接写入 CI 故障、航班 `C05->B12`、`ci:pr-412` 等测试答案 | **完全成立** | 删除全部场景特定示例，改为领域通用 JSON Schema 状态转移提示词；新增静态源码与运行期提示词反泄漏单测 | `check_pa_51.py` 触发 `0` 项；`pytest` 提示词泄漏扫描全绿 |
| **P0-2** | `WHISPER_INITIAL_PROMPT` 含 `CA1502/B12/C05/302会议室/顺丰冷链` 等测试实体 | **完全成立** | `src/pa/perception.py` 将默认 `WHISPER_INITIAL_PROMPT` 置为空字符串 `""`，增加通用繁简映射表与连字符编号规范化 | 零提示词下完成全部真实 `.wav` 转写，`with_source_priors` 仅作为独立消融项单列 |
| **P0-3** | 原始 `event_id` 与 `evidence_ref` 文件名拼入提示词暴露答案；`S5` 全部预设 `urgent_hint=true` | **完全成立** | `scheduler.py` 在入口分配运行期不透明别名 `ev#001` / `ref#001` 并清洗文本回显；默认 `use_source_priors=False` 屏蔽 `urgent_hint`；`S6` 归回开发回归集 | 模型请求载荷中零原始文件名与事件 ID |
| **P0-4** | `must_contain_any` 宽松评分（错答时间 `09:30`、答反“CI 通过”或“去 C05”仍满分；合并通知只计 1 分） | **完全成立** | 新建 `src/pa/evaluator.py` 与 Gold Schema v2：分句极性/否定/作废旧值分析、`required_fields` 全满足、`forbidden_fields` 拦截、单通知多事项无冲突认领、运行时物理禁读 `gold.json` | 4 个评分器反例（错时间、反极性、旧登机口、五合一通知）单测 100% 精准识别 |
| **P0-5** | `B0/B2` 前台问答仅喂入固定占位短语，无真实事实，且基线间汇总义务不对称 | **完全成立** | 六组基线统一注入 `initial_matters`、截至 `asked_ms` 的 `900-token` 时间序历史上下文、`max_tokens=220` 回答预算与对称到期 `digest` 汇总义务；`B2` 明确标注为自建固定窗口策略 | `B0` 在 `c=1` 下问答准确率达 `83.33%`、汇总召回 `88.10%`，成为真正强基线 |
| **P0-6** | 复用同一 `--db-path` 时 `seen_events`、`outbox`、`usage_ledger` 跨轮污染导致 0 调用假结果 | **完全成立** | `store.py` 全部 8 张 SQLite 表以 `run_id` 分区；默认 `session_mode="fresh"` 每次分配新 UUID `run_id`，显式区分 `fresh / resume / persistent` | 连续同路径重复回放单测验证每轮模型调用与账本完全独立 |
| **P0-7** | 唤醒门控自打分循环标定、`pa calibrate` 阈值未接入回放、$\lfloor\alpha(m+1)\rfloor=0$ 无保证、动态抬阈值破坏风险、70.7% 误称无效唤醒识别率 | **完全成立** | 建立独立人工标注集 `C1–C6`（`N=216, m=72`），持久化并由运行时自动加载 `wake_gate_calibration.json`；按 $k_{\max}=\lfloor\alpha(m+1)-1\rfloor < 0$ 回退 $\hat{\tau}=0.0$ 全放行；固定 $\hat{\tau}_{\text{drop}}$ 与动态 $\tau_{\text{defer}}(\hat{\rho}_t)$ 解耦；分别报告 `TN Filter Rate` 与 `Overall Wake Suppression Rate` | $\alpha=0.01$ 自动触发全放行；$\alpha=0.03$ 校准阈值 `0.73502` 实装运行 |
| **P1-8** | 整批最大 `event_time` 替旧事件翻盘、`cancel > revert > upsert` 锁死“取消后重开”、Guided-JSON 限 3 条丢事件、策略仅匹配主题词不懂成功/失败极性 | **完全成立** | 操作级 `source_event_ids` 与按事项独立 `event_time_ms` 水位线；按时序支持 `CANCELLED -> REOPENED` 与同名消歧；`>4` 事件按 3 条自动切片；`policy.py` 支持 `failure/success/cancelled/changed` 极性与 TTL 过期；改称“版本化事项状态管理” | `A@150 + B@100 + C@200`、取消重开、五急事拆批、仅 CI 失败提醒等反例全部通过 |
| **P1-9** | 抢占机制与 `Linger/PolyStrata` 边界不清；SSE `close()` 无法中断长 Prefill；盲目假定缓存命中与 `continue_final_message`；Guided-JSON 续写丢 Schema；残缺输出投递 | **完全成立** | 显式 `BackendCapabilities`（不靠 IP 判断）；`_InterruptibleHandler` `socket.SHUT_RDWR` 支持 Prefill 中断与四阶段时间戳；实现五动作 `VersionAwareRecoveryController`；Guided-JSON 强制 `RESTART`；残缺流标 `incomplete_aborted`；加入反饥饿老化 | 232 次真机抢占实验覆盖 `prefill/early/mid/late/multi` 与 `cache_disabled` 降级 |
| **P1-10** | 全局 `_urgent_semantic_in_flight` 屏障导致 `S6` 无关问答也被阻塞至 `5,740 ms` | **完全成立** | `scheduler.py` `_wait_dependencies` 按问题实体词与作用域匹配在途批次，无关问题 `0 ms` 等待直通，严禁伪首字回执 | `S12` 真机实测无关提问等待 `0.0 ms`（`c=2` 首字 `153 ms`，`c=1` `211 ms`），关联提问等待 `1.95~2.40s` |
| **P1-11** | Token 记账不对称扣除缓存、中断流漏记 Token、单次运行无置信区间 | **完全成立** | 主指标采用完整 `All Logical Tokens`；中断未返回 `usage` 的半截流按 `tokenizer_estimated` 计入并单独披露；对称报告 `cached=0`；主实验执行 3 随机种子交错 + 2,000 次分层配对 Bootstrap | 全部数字可由 `artifacts/experiments/qwen35_9b_*` 逐请求重算 |

---

## 4. 修改前后的架构差异对照

| 模块层级 | 修改前（`v1 · 1132ea8`） | 修改后（`v2 · fix/audit-v2-hardening`） |
|---|---|---|
| **感知与输入边界** | Whisper 带测试实体提示词；原始文件名与 `event_id` 暴露给 LLM；直接使用 `urgent_hint` | `WHISPER_INITIAL_PROMPT=""`；入口统一映射 `ev#001 / ref#001` 并做正则边界脱敏；默认关闭 `urgent_hint` 来源先验 |
| **唤醒门控 (`wake_gate.py`)** | 启发式特征自生标签，回放写死 `tau=0.24`，负载直接抬高丢弃阈值 | 独立校准集 `C1–C6` 持久化 `wake_gate_calibration.json`（$\hat{\tau}_{0.03}=0.73502$），$k_{\max}<0$ 全放行回退，固定 $\tau_{\text{drop}}$ 与动态 $\tau_{\text{defer}}(\hat{\rho}_t)$ 解耦 |
| **状态与策略 (`reducer/semantic/policy`)** | 整批共享最大时间戳；固定类型优先级；单次最多 3 个 op；仅关键词匹配 | 操作级 `source_event_ids` + 按事项独立水位线；批内时间因果演进（支持取消后重开与同名消歧）；超容量自动按 3 条拆批；策略支持极性条件与 TTL 栈 |
| **调度与恢复 (`model/scheduler`)** | 普通流读取后断开（无法打断 Prefill）；中断后仅无脑 `prefix_resume` 或重算；全局屏障阻塞所有 Chat | `_InterruptibleHandler` 异步 `socket.SHUT_RDWR` 打断 Prefill/解码；五动作 `VersionAwareRecoveryController`；按事项实体依赖图决定前台等待；显式 `BackendCapabilities` |
| **存储与评分 (`store/evaluator`)** | 全局无 `run_id` 表易跨轮污染；运行时耦合简单关键词 `must_contain_any` | 8 表全量 `run_id` 隔离 + 同事务 `commit_matter_and_outbox` + 投递前二次校验；独立事后 `evaluator.py` 分句极性/禁用旧值/多事项合并评分 |

---

## 5. 核心算法与实现细节

### 5.1 保形风险校准唤醒门控（有限样本阶数与双阈值解耦）
设独立校准集 $\mathcal{D}_{\text{cal}}$ 中人工标注为关键事项正例的样本得分为升序序列 $s_{(0)} \le s_{(1)} \le \dots \le s_{(m-1)}$（$m = 72$）。对目标漏报风险上限 $\alpha \in (0, 1)$：
$$k_{\max} = \lfloor \alpha (m + 1) - 1 \rfloor$$
- 若 $k_{\max} < 0$（正例样本量不足以在有限样本下支撑该 $\alpha$，如 $m=72, \alpha=0.01 \implies k_{\max}=-1$），强制设 $\hat{\tau}_{\alpha} = 0.0$ 并置 `pass_all_fallback = True`（保守全放行）；
- 若 $k_{\max} \ge 0$，取 $\hat{\tau}_{\alpha} = s_{(k_{\max})}$ 作为**运行期恒定不变的永久丢弃线**；
- 实时槽位利用率 $\hat{\rho}_t \in [0, 1]$ 仅调制即时唤醒线 $\tau_{\text{defer}}(\hat{\rho}_t) = \min(0.95,\, \hat{\tau}_{\alpha} + \gamma \max(0, \hat{\rho}_t - \rho_0))$：得分 $s < \hat{\tau}_{\alpha}$ 且属纯附和/低新颖度噪声才折叠丢弃；$\hat{\tau}_{\alpha} \le s < \tau_{\text{defer}}(\hat{\rho}_t)$ 进入 `_digest_buffer` 延后汇总；$s \ge \tau_{\text{defer}}(\hat{\rho}_t)$ 唤醒状态更新。

### 5.2 按事项独立水位线与五动作业务感知恢复
1. **独立水位线防回滚**：微批内每条状态更新 $o$ 关联其真实证据子集 $E_o \subseteq B$，该事项的事件时间取 $t_o = \max_{e \in E_o} e.\text{event\_time\_ms}$。若目标事项当前 $M.\text{last\_event\_time\_ms} > t_o$，该操作单独判定为 `STALE_IGNORED`，绝不受同批其他较新无关事件 $e' \notin E_o$ 干扰。
2. **中断重获槽位前的五动作状态机**：后台请求 $r$ 在提交时绑定 `(bound_matter_key, bound_matter_rev, bound_policy_rev)` 与 `recovery_validator`。当 $r$ 被前台对话抢占并在稍后重新排到队首时，先执行 `VersionAwareRecoveryController.decide()`：
   - 事项已取消，或更新版本已被其他任务投递 $\implies$ `DISCARD`（零额外模型调用直接作废）；
   - 当前最新策略将该事项路由改为 `DIGEST` $\implies$ `REROUTE`（移入汇总缓冲，停止单条生成）；
   - 事项 `rev` 已递增且需即时提醒：若旧版本已对外投递则 `CORRECT`（重写提示词附加 `[更正]` 与最新证据重算），否则 `RESTART`（用最新事项快照从头生成）；
   - 事项与策略均未变：若 `req.json_schema is None`、后端支持 `continue_final_message`、`allow_prefix_resume=True` 且已有非空前缀则 `RESUME`，否则自动回退 `RESTART`。

---

## 6. 关键代码位置与核心源码片段

### 6.1 独立校准阶数与全放行回退（`src/pa/wake_gate.py`）
```python
k_max = math.floor(alpha * (m + 1) - 1)
if k_max < 0:
    return ConformalCalibrationResult(
        alpha=alpha, tau_alpha=0.0, empirical_fnr=0.0,
        wake_suppression_rate=0.0, true_negative_filter_rate=0.0,
        num_positives=m, num_negatives=n_neg, num_total=n_total,
        pass_all_fallback=True, dataset_hash=dataset_hash, config_hash=config_hash,
    )
tau = float(pos_scores[min(k_max, m - 1)])
```

### 6.2 异步 Socket 中断（支持 Prefill 首字前抢占）与五动作恢复控制器（`src/pa/model.py`）
```python
def interrupt() -> None:
    nonlocal abort_requested_ms
    with lock:
        if abort_requested_ns_holder:
            return
        abort_requested_ns_holder.append(time.monotonic_ns())
        abort_requested_ms = now_ms_fn()
        sock = active_resp_holder[0] if active_resp_holder else None
    if sock is not None:
        with suppress(*_SOCKET_ERRORS):
            sock.shutdown(socket.SHUT_RDWR)
```
```python
class VersionAwareRecoveryController:
    @staticmethod
    def decide(req: GenerationRequest, partial_text: str, now_ms: int,
               mode: str, capabilities: BackendCapabilities) -> RecoveryDecision:
        if mode == "version_aware_resume" and req.recovery_validator is not None:
            decision = req.recovery_validator(req, partial_text, now_ms)
        elif mode == "version_aware_resume" and req.deadline_ms is not None and now_ms > req.deadline_ms:
            return RecoveryDecision(RecoveryAction.DISCARD, "expired")
        elif mode in ("prefix_resume", "version_aware_resume"):
            decision = RecoveryDecision(RecoveryAction.RESUME, "continue partial generation")
        else:
            return RecoveryDecision(RecoveryAction.RESTART, "restart from token zero")

        if decision.action == RecoveryAction.RESUME and (
            req.json_schema is not None or not capabilities.supports_continue_final_message
            or not req.allow_prefix_resume or not partial_text.strip()
        ):
            return replace(decision, action=RecoveryAction.RESTART, reason="prefix continuation unavailable")
        return decision
```

### 6.3 入口不透明别名脱敏与按事项依赖图等待（`src/pa/scheduler.py`）
```python
async def _wait_dependencies(self, turn: ChatTurn) -> int:
    tokens = _entities(turn.text) | {k.lower() for k in turn.related_matters}
    if any(tokens & _signal_tokens(e) or e.scope in turn.related_matters for e in self._semantic_buffer):
        self._flush_semantic()
    for key, delta in self._pending_matter_deltas.items():
        if tokens & _entities(delta.new_summary):
            tokens.add(key.lower())
    waits = [done.wait() for done, entities, scope in self._in_flight_batches.values()
             if tokens & entities or scope in turn.related_matters]
    if not waits:
        return 0
    start = self.now_ms()
    try:
        await asyncio.wait_for(asyncio.gather(*waits), timeout=min(5.0, self.max_wait_s))
    except TimeoutError:
        pass
    return self.now_ms() - start
```

### 6.4 Outbox 投递前二次校验与分句极性独立评分（`src/pa/store.py` & `src/pa/evaluator.py`）
- `src/pa/store.py`：`commit_matter_and_outbox` 在同一 SQLite 事务内写入事项新版本并撤销同 `run_id + matter_key` 下未发出的旧 `pending` 记录；`verify_and_deliver` 在真正置为 `delivered` 前再次比对最新 `(matter_rev, policy_rev, ActionRoute)`。
- `src/pa/evaluator.py`：`analyze_clauses` 逐子句解析否定/作废/恢复极性，先校验整条通知无矛盾且未触碰有效态下的 `forbidden_fields`（否则直接记 `false_interruptions += 1`），再按 `evidence_requirements` 与 `delivery_deadline_ms` 一次性认领所有匹配的 `matter_id`。

---

## 7. 数据集构建与防泄漏机制

全仓共 **120 条正式计分独立轨迹**（`5,609` 事件、`303` 对话、`153` 张 `.png`、`115` 段 `.wav`）：
1. **开发回归集 `benchmarks/traces`（`S1–S6`，6 条，82 事件 / 8 对话 / 12 PNG / 7 WAV）**：保留原始六场景（`S6` 不再称为盲测），修正 `S5` 文档与实际五件急事的一致性。
2. **独立校准集 `benchmarks/calibration`（`C1–C6`，6 条，216 事件 / 36 PNG / 6 WAV）**：含 `event_labels.json` 独立人工标注（`72` 正例 / `144` 负例），与开发及测试模板零重叠。
3. **独立盲测集 `benchmarks/blind_test`（`S7–S12`，6 条，94 事件 / 19 对话 / 9 PNG / 6 WAV）**：`S7` 低频长时序、`S8` 持续洪峰多轮插问、`S9` 未见领域（口腔门诊/高铁检票/生鲜冷藏柜/厨房渗水传感）、`S10` 在途并发失效恢复、`S11` 乱序 + 取消重开 + 同名面试消歧、`S12` 关联与无关提问延迟对照。
4. **参数化配对泛化集 `benchmarks/parametric`（`p001..p096`，96 条，3,840 事件 / 192 对话 / 96 PNG / 96 WAV）**：12 个全新服务领域模板族 × 正反极性 × `ABA`（恢复原值）/`ABC`（保持新值）严格配对 × `0%/35%/70%/90%` 冗余度。
5. **持续开环压力集 `benchmarks/stress`（6 条，1,377 事件 / 84 对话）**：`smoke_60s`（60s）及 `light`（300s，75 事件 + 10 对话）、`near_saturated`（300s × 2，每条 210 事件 + 15 对话）、`overloaded`（300s × 2，每条 420 事件 + 19 对话）。

**防泄漏四重硬约束**：① 生产提示词与 Whisper 零测试集实体；② 原始 `event_id` 与文件名全量替换为 `ev#001 / ref#001`；③ 运行时严禁读取 `gold.json`（仅 `evaluator.py` 事后读取）；④ SQLite 全表按 `run_id` 分区，每次 `run_replay` 校验 `manifest.json` 与媒体文件 SHA-256。

---

## 8. 实际运行的模型与软硬件信息

- **本地客户端（感知与开环调度）**：Apple M5 Mac（16 GB 统一内存，macOS），Python `3.12+`，Apple `Vision.framework` 原生 OCR + 2.2× Lanczos ROI 重验，本地 `whisper.cpp`。
- **远程 GPU 推理节点**：Linux Slurm GPU 节点，单张 **NVIDIA GeForce RTX 3090（24,576 MiB 显存，Driver `595.99.02`）** 独立承载单个推理服务实例。
  - **模型**：`Qwen/Qwen3.5-9B`（`Qwen3_5ForConditionalGeneration`，混合 Gated-Delta-Net Mamba 线性注意力 + 全注意力架构，`--dtype bfloat16 --language-model-only` 仅模型权重即占 `16.80 GiB`）。
  - **引擎与参数**：`vLLM 0.26.0`，`--max-model-len 8192 --gpu-memory-utilization 0.90 --enable-prefix-caching --enforce-eager`，单槽主实验 `--max-num-seqs 1`，双槽对照 `--max-num-seqs 2`，采样 `temperature=0.0`，`enable_thinking=false`。
  - **在线推理 `nvidia-smi` 实测遥测**：单槽解码期间显存占用 **`21,960 MiB / 24,576 MiB`（`89.4%`）**，GPU 利用率 `40%`，显存带宽利用率 `39%`，功耗 `232.32 W`。
  - **混合架构物理发现**：`vLLM 0.26.0` 为保证注意力页不小于 `Qwen3.5-9B` 的 Mamba 状态页，启动时自动将 Prefix Cache 块大小设为 **`528 tokens`**（`Mamba cache mode = 'align'`），且流式接口未回填 `prompt_tokens_details.cached_tokens`（恒报告 `0`，而服务端引擎日志在长提示词抢占实验中记录 `Prefix cache hit rate: 20.2%`）。

---

## 9. 所有主要实验原始数值

### 9.1 `S1–S12` 六基线三随机种子主实验（`c=1` 216 轮 & `c=2` 216 轮，每变体 36 轮汇总/均值）

| 并发配置与方法 | `All Logical Tokens` | 信号侧 Token | 相对 `B0` 总降幅 | 未缓存 Prompt | 生成 Completion | 被抢占 Preempted | 重算 / 续写 (`Rst / Res`) | 服务端精确 / 本地估算 | 最终关键召回 (`Critical`) | 按时关键召回 (`On-Time`) | 每轨迹误打扰 (`36` 轮总和) | 问答准确率 (`Chat QA`) | 汇总召回 (`Digest`) | 轨迹 Chat TTFT P50 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` · `B0 (direct)` | `151,467` | `122,157` | `0.00%` | `137,214` | `14,253` | `0` | `0 / 0` | `151,467 / 0` | `83.33%` | `73.61%` | `1.75` (`63`) | `83.33%` | `88.10%` | `8,724.6 ms` |
| `c=1` · `B1 (direct_priority)` | `151,817` | `122,507` | `-0.23%` | `137,495` | `14,322` | `0` | `0 / 0` | `151,817 / 0` | `83.33%` | `53.98%` | `1.75` (`63`) | `83.33%` | `83.33%` | `1,014.4 ms` |
| `c=1` · `B2 (custom_window)` | `82,872` | `53,562` | `45.29%` | `72,372` | `10,500` | `0` | `0 / 0` | `82,872 / 0` | `60.97%` | `43.06%` | `0.67` (`24`) | `83.33%` | `88.10%` | `1,654.2 ms` |
| `c=1` · `B3 (deterministic_no_crc)` | `44,599` | `25,939` | `70.56%` | `35,353` | `9,246` | `0` | `0 / 0` | `44,599 / 0` | `93.52%` | `85.56%` | `0.17` (`6`) | `86.36%` | `88.10%` | `3,421.3 ms` |
| `c=1` · `C0 (chat_only)` | `29,310` | `0` | `N/A` | `26,625` | `2,685` | `0` | `0 / 0` | `29,310 / 0` | `0.00%` | `0.00%` | `0.00` (`0`) | `83.33%` | `0.00%` | `513.5 ms` |
| **`c=1` · `A (matter)`** | **`58,699`** | **`40,213`** | **`61.25%`** | `47,437` | `11,262` | `7,419` | `6,796 / 1,468` | `51,280 / 7,419` | **`97.22%`** | **`77.64%`** | **`0.08` (`3`)** | **`90.91%`** | `80.95%` | **`3,505.6 ms`** |
| `c=2` · `B0 (direct)` | `151,505` | `122,165` | `0.00%` | `137,225` | `14,280` | `0` | `0 / 0` | `151,505 / 0` | `83.33%` | `83.33%` | `1.75` (`63`) | `78.79%` | `88.10%` | `3,426.2 ms` |
| `c=2` · `B1 (direct_priority)` | `151,430` | `122,090` | `0.05%` | `137,219` | `14,211` | `0` | `0 / 0` | `151,430 / 0` | `83.33%` | `81.71%` | `1.75` (`63`) | `78.79%` | `88.10%` | `338.0 ms` |
| `c=2` · `B2 (custom_window)` | `83,154` | `53,814` | `45.11%` | `72,542` | `10,612` | `0` | `0 / 0` | `83,154 / 0` | `60.97%` | `47.08%` | `0.75` (`27`) | `78.79%` | `88.10%` | `401.7 ms` |
| `c=2` · `B3 (deterministic_no_crc)` | `44,505` | `25,857` | `70.62%` | `35,317` | `9,188` | `0` | `0 / 0` | `44,505 / 0` | `93.52%` | `90.23%` | `0.17` (`6`) | `86.36%` | `88.10%` | `2,935.0 ms` |
| `c=2` · `C0 (chat_only)` | `29,340` | `0` | `N/A` | `26,625` | `2,715` | `0` | `0 / 0` | `29,340 / 0` | `0.00%` | `0.00%` | `0.00` (`0`) | `81.82%` | `0.00%` | `215.2 ms` |
| **`c=2` · `A (matter)`** | **`52,784`** | **`34,538`** | **`65.16%`** | `41,770` | `11,014` | `1,505` | `1,776 / 0` | `51,279 / 1,505` | **`98.61%`** | **`89.31%`** | **`0.17` (`6`)** | **`90.91%`** | `80.95%` | **`3,212.5 ms`** |

- **分片 Token 降幅（`c=1` / `c=2`）**：
  - 高频冗余与洪峰 `S1 + S8`：`B0 = 51,183 → A = 4,818`（**`90.59%`**）/ `c=2`: `51,198 → 4,434`（**`91.34%`**）；
  - 开发集 `S1–S6`（含 `S5`）：`63,141 → 22,152`（**`64.92%`**，最终关键召回 **`100.00%`**）/ `c=2`: `63,179 → 19,527`（**`69.09%`**，按时召回 **`96.67%`**）；
  - 常规开发集 `S1–S4, S6`：`57,852 → 16,756`（**`71.04%`**）/ `c=2`: `57,867 → 14,700`（**`74.60%`**，按时召回 **`100.00%`**）；
  - 零冗余五急事反例 `S5`：`5,289 → 5,396`（**`-2.02%`**）/ `c=2`: `5,312 → 4,827`（**`+9.13%`**）；
  - 独立盲测集 `S7–S12`：`88,326 → 36,547`（**`58.62%`**，`B2` 仅 `36.61%`）/ `c=2`: `88,326 → 33,257`（**`62.35%`**，`B2` 仅 `36.58%`）。
- **2,000 次分层配对 Bootstrap 95% CI（`A` vs `B0`）**：
  - `c=1`：`token_saving = +61.25% [39.91%, 75.53%]`，`delta_chat_ttft_p50_ms = -5,219.0 [-8,495.5, -2,735.3]`，`delta_false_interruptions = -1.67 [-2.25, -1.08]`；
  - `c=2`：`token_saving = +65.16% [48.29%, 77.48%]`，`delta_chat_accuracy = +12.12% [+2.78%, +22.73%]`，`delta_false_interruptions = -1.58 [-2.17, -1.08]`。

### 9.2 参数化未见领域 24 轨迹配对实验（72 轮）与冗余度曲线
- 汇总：`B0 = 251,026` Tokens（误打扰 `424`，TTFT `36,213.7 ms`），`B2 = 78,386`（降幅 `68.77%`），**`A = 53,970`（降幅 `78.50%`，CI95 `[77.21%, 79.64%]`，误打扰 `24`，TTFT `3,052.0 ms`）**。
- 按输入冗余度分层：`0%` 冗余降幅 **`65.96%`**（`61,557 → 20,952`）、`35%` 冗余降幅 **`75.69%`**（`62,278 → 15,141`）、`70%` 冗余降幅 **`79.21%`**（`63,359 → 13,171`）、**`90%` 冗余降幅 `92.63%`**（`63,832 → 4,706`）。

### 9.3 持续五分钟（300s）开环高频压力测试（12 轮，`c=1`）
- `light`（300s / 75 事件 / 10 对话）：`B0` `23,748` tok（84 调用，TTFT P50 `1,561 ms`），`B2` `22,440` tok（76 调用，`328 ms`），`A` `25,528` tok（39 调用，`2,736 ms`，排空 `113,887 ms`，饥饿 `26`）；
- `near_saturated`（300s / 210 事件 / 15 对话）：`B0` `58,012` tok（223 调用，误打扰 `44`，TTFT P50 `5,232 ms`），`B2` `40,547` tok（122 调用，`359 ms`），**`A` `49,395` tok（66 调用，误打扰 `12`，TTFT P50 `1,252 ms`，排空 `5,542 ms`，饥饿 `24`）**；
- `overloaded`（300s / 420 事件 / 19 对话）：`B0` `106,846` tok（436 调用，最大积压队列 `16`，误打扰 `85`，TTFT P50 `7,725 ms`，排空 `11,611 ms`），`B2` `63,877` tok（179 调用，`408 ms`），**`A` `69,125` tok（82 调用，`-81.2%` 调用，误打扰 `15`，TTFT P50 `272 ms` [奇数轮无关提问 `141~272 ms`，偶数轮关联提问 `5,143~5,242 ms`]，完整回答延迟 P50 `1,702 ms`，排空 `6,056 ms`，客户端峰值内存 `56.4 MB`）**。

---

## 10. Token 计算公式与统计范围

- **主指标公式**：$\text{All Logical Tokens} = \sum_{u \in \mathcal{U}_{\text{all}}} (u.\text{prompt\_tokens} + u.\text{completion\_tokens})$，覆盖全部信号判断、Stage-B 语义提取、提醒生成、策略编译、用户问答、到期汇总、被抢占半截流、重算、前缀续写及排空请求。
- **降幅分母冻结**：在各预设分片上统一按 $\text{Saving} = 1 - \sum T_A / \sum T_{B0}$ 计算，严禁按单轨迹百分比简单平均放大降幅。
- **中断流与对称缓存**：客户端 `socket.SHUT_RDWR` 中断导致服务端未发回末尾 `usage` 的半截请求，统一由 `TokenizerAdapter` 按实际发送上下文与已接收流文本估算并显式归入 `estimated_tokens`（如 `c=1` 主实验中 `A` 含 `51,280` `server_reported` + `7,419` `tokenizer_estimated` = `58,699` 总 Token），绝不漏记；`B0/B2/A` 对称报告 `cached_tokens`（在 `Qwen3.5-9B` `528-token` 页对齐下均为 `0`），绝不单方面扣减 `A` 的缓存；本地 OCR/ASR 感知调用次数与毫秒耗时独立列示。

---

## 11. `B0 / B1 / B2 / B3 / C0 / A` 对照公平性说明

1. **相同模型与感知输入**：全部方法使用同一 `Qwen/Qwen3.5-9B` 服务实例、`temperature=0.0`、`enable_thinking=false` 及完全相同的多模态感知文本（通过 `preloaded_bundle` 保证字节级一致，感知消融变体除外）。
2. **对称问答证据预算**：无状态基线 `B0 / B1 / B2 / C0` 在每次问答时均获得 `initial_matters` + 截至 `asked_ms` 按时间序装满 `max_context_tokens = 900` 的真实观测历史；有状态方法 `B3 / A` 获得截至 `asked_ms` 相同预算的事项快照；所有方法问答生成上限统一为 `max_tokens = 220`。
3. **一致业务义务**：当存在免打扰延后信号时，`B0 / B1 / B2 / B3 / A` 均必须在策略到期或流结束时生成 `digest` 摘要并接受相同的 `digest_recall` 评分，不允许任何方法靠静默丢弃延后事项省 Token。
4. **准确命名**：`B2` 全文统一标记为 `custom_window`（本项目自建固定窗口合批 + 精确去重 + 前台优先基线），不称为 `Linger` 原生评测。

---

## 12. 反例测试与自动化门禁验证结果

1. **第一轮审查脚本原样复查**：执行 `uv run python /Users/xx/Downloads/check_pa_51.py .`，输出 **触发 `0` 项**。
2. **10 项核心反例与扩展边界自动化门禁**：执行 `uv run python scripts/verify_counterexamples.py`（`100% PASSED`），覆盖：
   - 生产提示词零测试集实体与运行期 `ev#001/ref#001` 匿名化；
   - 评分器对错误时间（`09:30` vs `10:00`）、错误极性（“CI 通过” vs “CI 失败”）、已作废登机口（“B12 作废去 C05”）及单条五合一合并通知的精确判分；
   - 同一 `--db-path` 连续重复回放零状态污染；
   - CRC 正例不足（$k_{\max} < 0$）时的 `tau = 0.0` 全放行回退；
   - `A@150` 收到旧 `B@100` 与无关新 `C@200` 严禁回滚至 `B`；
   - 同一事项先取消再明确重新发布（`CANCELLED -> REOPENED`）；
   - 两个同名会议/面试并存消歧；
   - 五个独立语义事项同批到达自动拆批零遗漏；
   - 通知生成期间修改免打扰规则触发 `REROUTE / Outbox Revoke`；
   - “仅 GitHub CI 失败时通知，CI 成功静默”与 TTL 到期自动恢复。
3. **全量单元测试**：`uv run pytest -v` 共 **158 项测试全部通过**。

---

## 13. 专项消融实验核心数据

完整表格见 `docs/experiments/ablation-results.md`：
1. **CRC 阈值扫描（`C1–C6`, `N=216, m=72`）**：$\alpha=0.01 \to \hat{\tau}=0.0$（全放行回退）；$\alpha=0.03 \to \hat{\tau}=0.73502$（校准集永久丢弃漏报 `0.00%`，真负例过滤率 `52.78%`，总唤醒抑制率：校准集 `35.19%`、开发集 `70.73%`、盲测集 `54.26%`）。
2. **单槽四模式抢占微基准（232 次真机试验）**：
   - `Prefill` 首字前抢占将前台 TTFT 从 `13,520 ms` 降至 `135.2 ms`（**提速 `100.0×`**）；
   - 跨 `528-token` 页边界（~`1,480` prompt tokens，热缓存，`valid_state`）下，`version_aware_resume` 较 `abort_restart` 缩短后台完成耗时 **`5.0 秒`**（`18,811 → 13,806 ms`），避免重复解码；
   - 事项失效（`invalidated_state`）时，`version_aware_resume` 较盲目 `prefix_resume` 在多阶段下节省 **`52.5%~71.4%`** 逻辑 Token（如连续三次抢占 `multi` 下 `1,780 → 510` Tokens，后台耗时 `15,426 → 3,367 ms`；长上下文下减少 **`88%~90%`** 无效解码）。
3. **16 变体单变量消融（`S1–S12`, 192 轮真机运行，参考 `A = 19,540` Tokens / 按时召回 `79.31%` / 误打扰 `1` / TTFT `3,521.7 ms`）**：
   - `no_matter_versioning`：Token **`+14.93%`***，误打扰 **`1 → 9` (`9×`*)**，按时召回 **`-16.25%`***，TTFT **`+724.3 ms`***；
   - `no_wake_gate`：Token **`+13.27%`**，按时召回 **`-18.33%`***；`fixed_tau_gate`：Token `+6.10%`，按时召回 `-8.33%`；
   - `no_event_time_watermark`：最终召回 `97.22% → 87.50%`，按时召回 **`-11.39%`***；
   - `no_outbox_recheck`：误打扰 **`1 → 5` (`5×`*)**；
   - `no_roi_recheck`：感知耗时 `-54.5%`，但最终召回跌至 `88.89%`、按时召回 **`-10.00%`***；
   - `no_stream_abort`：省去中断重算使 Token `-12.23%`*，但 Chat TTFT 显著恶化 **`+1,763.1 ms`***（`5,284.8 ms`）；
   - `no_prefix_cache`：Token **`+7.69%`***；`with_source_priors`：Token `+4.30%`，按时召回 `-5.83%`*；`generic_openai`：Token `+25.60%`*，TTFT `7,300.0 ms`*。
4. **`S12` 前台依赖等待消融**：`A` 在 `c=1` 下无关提问等待 `0.0 ms`、首字延迟 `210.7 ms`（`c=2` 为 `153.0 ms`），关联在途提问等待 `2,404.0 ms`（`c=2` 为 `1,950.0 ms`）准确回答最新检票口。

---

## 14. 尚未解决的问题与失败案例

详见 `docs/experiments/failure-analysis.md`，核心未决问题共七项：
1. **混合全集降幅为 `61.25% (c=1) / 65.16% (c=2)`，未在含零冗余/短多实体盲测的全集达到 `80%`**：除零冗余理论边界（`S5`）外，主因是免打扰期间含时间词的非关注消息仍会先进入 Stage-B Guided-JSON `semantic_extract` 消耗 `800~1,180` Tokens 后才被路由至汇总（对比无 Stage-B 的 `B3` 全集降幅已达 `70.56%`、常规开发集达 `82.12%`）。
2. **`S5` 单槽前台优先引发后台通知迟到**：`c=1` 下五件急事最终召回 `100%`，但因在 `5,883 ms` 抢占让位给 `207-token` 用户问答，后三条提醒超截止线（按时召回 `40%`，`c=2` 升至 `80%`）。
3. **`S2` 跨模态无共享会话 ID 的重复提醒**：终端截图与室友语音同时报告 3090 故障，被拆为两条相邻告警，产生 `1` 次重复打扰。
4. **`Qwen3.5-9B` 混合架构 `528-token` 缓存页对齐与 `cached_tokens=0` 报告盲区**：短提示词无法命中服务端页级 Prefix Cache。
5. **中文数字排版空格与严格子串匹配的张力**：`Qwen3.5-9B` 输出 `教三 -205` / `维修台 1 号` 与金标 `教三-205` / `维修台1号` 差半角空格，未做妥协性改判，`B0` 与 `A` 对称失分。
6. **`S7` 累积 12 条延后资讯时的 `max_tokens=128` 汇总尾部截断**。
7. **持续五分钟开环压测下的后台低优 Stage-B 饥饿（`starve = 24~38`）与 `light` 排空长尾**。

---

## 15. 当前实现与官方任务书验收标准逐项对照

对照官方任务书（`https://yinchao-ms-aiht2027.ms.show/5.1.html`）：

| 官方任务书核心要求 | 当前完成状态 | 实证与差距说明 |
|---|---|---|
| 面向低并发模型（`concurrency = 1~2`）的事件驱动框架 | **已达标并完成真机验证** | 单张 RTX 3090 运行 `Qwen/Qwen3.5-9B`（`--max-num-seqs 1` 与 `2`）完成 940 轮真机验证。 |
| 覆盖至少三个模态（如语音、图像/屏幕、文本通知） | **已达标** | 120 轨迹集成 `.jsonl` 消息流、`153` 张 `.png` 截图（OCR + ROI 重验）与 `115` 段 `.wav` 语音（VAD + `whisper.cpp`）。 |
| 支持用户实时对话交互与自然语言偏好/规则动态调整 | **已达标** | 支持免打扰、关注主题、成功/失败语义极性及 TTL 热更新，并同步重判在途任务。 |
| 低并发下保障前台对话低延迟响应，避免被后台信号淹没 | **已达标** | 单槽 `S1–S12` 对话 TTFT P50 平均缩短 `5,219 ms`；五分钟 420 事件过载压测下 TTFT P50 从 `7,725 ms` 降至 `272 ms`。 |
| 高频信号流场景下模型调用 Token 消耗降低 80% 以上（对比直推基线） | **高频冗余场景已达标（`90.6%~92.6%`）；低冗余混合全集为 `61.3%~65.2%`** | 在 `S1+S8` 高频洪峰（`90.59%~91.34%`）及 90% 冗余参数化流（`92.63%`）超过 80%；混合全集因包含零冗余反例与未前置过滤的 Stage-B 调用为 `61.25%~65.16%`，已定位明确优化路径。 |
| 独立可安装、模型无关、开源可复现 | **已达标** | 标准 `pyproject.toml` 独立包、MIT 协议、显式 `BackendCapabilities`、158 项自动化测试与完整原始 JSONL 台账。 |

---

## 16. 下一阶段开发计划（开题后 8 周路线图）

1. **第 1–2 周（消除 Stage-B 冗余排队与后台饥饿）**：在信号进入 `_semantic_buffer` 前执行 `PolicyEngine` 预路由，免打扰期非关注话题零模型开销直入汇总缓冲；按待汇总条目数自适应扩展 `digest` 生成预算并采用紧凑列表模板。
2. **第 3–4 周（跨模态指代融合与评分规范化）**：引入基于时间窗 + 故障/地点核心词图的跨模态事件合并（解决 `S2` 截图与语音双告警问题），并在评分器中增加对称的中英文数字排版空白符规范化选项。
3. **第 5–6 周（端侧多引擎横向实测与上游桥接）**：在 Apple Silicon 本地 `llama.cpp` 与 `PolyStrata` 上复现抢占与缓存恢复实验，对比纯 Transformer（`16-token` KV 页）与混合 Mamba（`528-token` 页）的前缀续写收益曲线，交付 `Linger` `proactive.Event` 标准桥接适配器。
4. **第 7–8 周（真实桌面常驻连接器与结题沉淀）**：封装可选的飞书/GitHub Webhook、日历与本地系统通知守护进程，开展真实日常工作流驻留测试并完成结题论文级实验报告。
