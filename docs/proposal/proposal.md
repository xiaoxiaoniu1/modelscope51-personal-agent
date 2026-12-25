# 课题 5.1 系统架构与算法设计方案（`v2.1-preview` 报名前定稿 RFC）

**面向低并发模型的事件驱动 Personal Agent 运行时：风险校准门控、版本化事项状态与业务有效性感知恢复（ModelScope AIHT2027 · 课题 5.1）**

> **统一核心研究问题**：
> 当低并发 Personal Agent（服务并发槽位 $C \in \{1, 2\}$）正在执行后台推理时，用户对话、新事件和规则变化同时到达，系统应如何决定**哪些事件值得唤醒模型、哪些状态需要更新，以及已经中断的后台任务应该续写、重算、改路由还是作废**。

---

## 1. 问题建模与上游生态定位

在单张消费级 GPU 或端侧推理环境中（如单张 24 GB RTX 3090 运行 `Qwen/Qwen3.5-9B` `bfloat16`，模型权重占 `16.80 GiB`，单槽在线推理显存达 `21,960 MiB`），并发槽位数物理受限于 $C \in \{1, 2\}$。多模态异步信号流（消息流 `.jsonl`、屏幕状态截图 `.png`、语音 `.wav`）与前台用户 Chat 共同竞争极窄的模型服务窗口：

1. **逐条直推（`B0`）的双重退化**：高频群聊附和与重复通知耗尽逻辑 Token 预算，同时在途后台请求造成长达数秒至十余秒的前台对话队头阻塞。
2. **静态固定窗口合批（`B2`）的状态失真**：难以处理跨窗口的“变更后取消/恢复原值”（`A → B → A`）、跨设备感知耗时差异导致的旧事件乱序晚到（$t_{\text{event}} < t^*_{\text{matter}}$ 但 $t_{\text{ready}}$ 更晚），以及“仅在故障失败极性下打扰、成功极性下静默”的细粒度用户规则。
3. **与出题方 `Linger` / `PolyStrata` 的边界划分**：
   - `Linger`（`docs/model-scheduling.md`）已在助理框架侧实现了后台任务停止信号、确认释放、重新入队、`max(1, hard-1)` 槽位保留与固定窗口 `EventSettle`；`PolyStrata` 提供了引擎级条件式解码时间片调度。
   - 本方案不重复包装上述已有能力，而是作为**模型无关的 Python 独立运行时层**，向上承接三模态粗细粒度感知与风险校准门控，向下通过显式 `BackendCapabilities` 适配任意 OpenAI 兼容服务端，重点攻克**中断恢复时的业务状态有效性失配**与**跨模态乱序版本一致性**。

---

## 2. 系统总体架构

```mermaid
flowchart LR
    subgraph In["三模态输入与防泄漏感知"]
        S1["IM/系统事件 (.jsonl)"]
        S2["窗口截图 (.png)\n帧哈希 + OCR + 2.2x ROI 重验"]
        S3["语音 (.wav)\nRMS VAD + whisper.cpp"]
        OP["不透明别名隔离\n(ev#001 / ref#001)"]
        S1 & S2 & S3 --> OP
    end

    subgraph Gate["1. 风险校准唤醒门控与策略预路由"]
        CRC["8 维通用结构与图特征\n独立校准固定丢弃线 τ_drop\n解耦动态延后线 τ_defer(ρ_t)"]
        PR["PolicyPreRouter (v2.1 新增)\n免打扰期无告警/无反转/无冲突普通消息\n跳过 Stage-B 直入汇总与问答快照"]
    end

    subgraph State["2. 版本化事项状态与语义策略"]
        RED["按事项独立 event_time_ms 水位线\n同批因果演进 (修改/取消/重开)\n同名消歧 & Guided-JSON 超限拆批"]
        POL["对话策略引擎 (PolicyRule)\n主题 + 极性谓词 + 作用域 + TTL"]
        DEP["按事项依赖的前台等待图\n无关对话 0 ms 直通 / 关联对话有界等待"]
    end

    subgraph Sched["3. 低并发抢占与业务感知恢复"]
        GW["PriorityModelGateway (C=1..2)\nPrefill/Decode 异步套接字中断\n四阶段抢占记账 & 反饥饿老化"]
        CTRL["VersionAwareRecoveryController\nRESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        GW <--> CTRL
    end

    subgraph Store["4. run_id 隔离存储与 Outbox"]
        OUT["SQLite (WAL) 同事务落盘\n投递前二次复核 (matter_rev, policy_rev)"]
    end

    OP --> CRC
    CRC -- "s < τ_drop" --> DROP["零模型调用折叠"]
    CRC -- "≥ τ_drop" --> PR
    PR -- "安全命中免打扰默认路由" --> RED
    PR -- "需语义解析" --> RED
    USER["用户实时 Chat"] --> POL & DEP
    POL --> RED & CTRL & OUT
    RED & DEP --> GW --> ENGINE["Qwen/Qwen3.5-9B\nvLLM --max-num-seqs 1..2"]
    ENGINE --> OUT
```

---

## 3. 三项核心技术机制设计

### 3.1 基于保形方法探索的风险校准轻量唤醒门控（`src/pa/wake_gate.py`）

1. **零测试实体泄漏的通用特征设计**：提取词法新颖度、时间/数值结构密度、否定/撤回极性词、与当前活跃事项集合的词面重合度、告警结构特征、附和模板标记及感知置信度共 8 维特征，耗时 `< 1 ms`。
2. **独立校准集与保守全放行回退**：使用与开发集、盲测集完全隔离的独立人工标注集 `C1–C6`（`N = 216` 事件，其中关键正例 $m = 72$、负例 $144$），按保形风险控制有限样本阶数 $k_{\max} = \lfloor \alpha(m+1) - 1 \rfloor$ 计算固定永久丢弃阈值 $\hat{\tau}_{\alpha}$ 并持久化至 `wake_gate_calibration.json`（同时记录样本数、正例数、数据集哈希与配置哈希）。当 $k_{\max} < 0$（如 $\alpha = 0.01, m = 72$）时，严格触发 $\hat{\tau}_{\alpha} = 0.0$ 保守全放行回退。
3. **固定丢弃阈值与动态负载延后解耦**：实时估计槽位利用率 $\hat{\rho}_t$，仅动态调整即时唤醒/延后分界线 $\tau_{\text{defer}}(\hat{\rho}_t) \ge \hat{\tau}_{\alpha}$。落入 $[\hat{\tau}_{\alpha}, \tau_{\text{defer}}(\hat{\rho}_t))$ 的信号滑入到期汇总缓冲而非永久丢弃，避免高负载抬高阈值破坏关键事项保留能力。

### 3.2 跨模态版本化事项状态管理、语义策略与 Outbox 二次复核（`src/pa/reducer.py`、`src/pa/semantic.py`、`src/pa/policy.py`、`src/pa/store.py`）

1. **逐操作溯源与按事项独立水位线**：在微批归约与 Guided-JSON 受约束语义提取中，每条状态操作显式绑定对应 `source_event_ids`，独立计算各事项的 `event_time_ms` 水位线（杜绝同批无关新事件替旧事件抬高时间戳覆盖最新状态）。
2. **批内时间因果序演进与容量拆批**：摒弃刚性的操作类型优先级（`cancel > revert > upsert`），按事项批内事件时序支持多次修改、取消后明确重开（`CANCELLED → REOPENED`）及同名不同实体消歧；当待提取微批超过单次 JSON Schema 容量上限时，自动按每批 3 条切片并区分解析失败、截断、未覆盖回退与显式 `noop`。
3. **带语义极性的对话策略与 Outbox 复核**：策略引擎支持主题词、作用域、TTL 自动过期及极性状态条件（区分 `failure / success / cancelled / changed`）；SQLite（WAL）按 `run_id` 隔离并在同一事务内持久化事项版本与 `pending` Outbox 记录，可见投递前执行 `verify_and_deliver` 原子复核最新 `(matter_rev, policy_rev)` 与幂等键。

### 3.3 业务状态有效性感知的低并发调度、缓存恢复与按依赖问答（`src/pa/model.py`、`src/pa/scheduler.py`）

1. **显式后端能力契约与四阶段异步中断**：通过 `BackendCapabilities` 显式声明流式中断、`continue_final_message`、Guided-JSON 与 Prefix Cache 支持情况（不靠 IP 地址猜测）；使用 `_InterruptibleHandler` 持有底层 socket，在 `Prefill` 或解码任一阶段执行 `socket.SHUT_RDWR` 异步中断，精确分离取消发起、流关闭、槽位释放与前台开始执行四阶段时间戳。
2. **五动作业务状态感知恢复（`VersionAwareRecoveryController`）**：被中断后台任务重获槽位前，结合实时事项版本、策略版本与截止期决策：
   - `RESUME`：事项与策略均未变且后端支持前缀续写（Guided-JSON 请求自动降级为 `RESTART` 以保持语法约束）；
   - `RESTART`：事项版本已更新但仍需即时通知，用最新快照重算；
   - `DISCARD`：事项已取消、过期或已被更新版本投递覆盖，直接作废释放槽位；
   - `REROUTE`：免打扰规则变更使原即时提醒改判为延后汇总，转入 `_digest_buffer`；
   - `CORRECT`：旧版本错误/过时通知已投递，生成带 `[更正]` 标记与最新证据的更正提醒。
   多次被抢占仍未完成的输出严格标记 `incomplete_aborted`，绝不伪装完整结果投递；同时设置 `max_bg_wait_ms` 反饥饿老化保护。
3. **按事项依赖关系的非阻塞前台问答**：取消全局在途阻塞屏障，前台提问仅在实体词或作用域命中在途批次时执行有界等待（保障读取最新事实），无关提问 `0 ms` 等待立即抢占执行，严禁使用“正在处理，请稍等”伪首字回执。

---

## 4. 真机实验核心结论摘要（单卡 RTX 3090 · `Qwen/Qwen3.5-9B` · 940 轮实测）

完整实验设置、逐场景数据、16 变体单变量消融、五分钟压测与失败案例详见 [experiment-log.md](../experiments/experiment-log.md)、[ablation-results.md](../experiments/ablation-results.md) 与 [failure-analysis.md](../experiments/failure-analysis.md)：

- **高频冗余与洪峰场景（`S1 + S8`）**：全链路逻辑 Token 降幅达 **`90.59%`（`c=1`）** 与 **`91.34%`（`c=2`）**，按时关键召回 `100.00%`、误打扰 `0`、问答准确率 `100.00%`；在 24 条未见领域参数化配对轨迹（`72` 轮）中整体降幅 **`78.50%`**（`0% → 35% → 70% → 90%` 冗余度下依次为 **`65.96% → 75.69% → 79.21% → 92.63%`**）。
- **全量 12 场景混合基准（`S1–S12`，含零冗余五急事反例 `S5` 与低冗余多实体盲测，3 种子共 432 轮）**：
  - `c=1`：全链路逻辑 Token 降幅 **`61.25%`**（优于固定窗口 `B2` 的 `45.29%`），最终关键召回 **`97.22%`**（`S1–S6` 达 `100.00%`，`B0` 全集为 `83.33%`），按时召回 **`77.64%`**（`B2` 为 `43.06%`），每轨迹误打扰从 `1.75` 降至 **`0.08`**，问答准确率从 `83.33%` 升至 **`90.91%`**，Chat TTFT P50 平均缩短 **`5,219.0 ms`**。
  - `c=2`：全链路逻辑 Token 降幅提升至 **`65.16%`**，最终关键召回 **`98.61%`**，按时关键召回提升至 **`89.31%`**，问答准确率显著提升 **`+12.12%`**。
- **抢占恢复专项微基准（232 次试验）与 `v2.1-preview` 策略预路由五分钟压测（98 次新增运行）**：事项失效时 `version_aware_resume` 较盲目 `prefix_resume` 节省 **`52.5%~71.4%`** 逻辑 Token、缩短单槽后台占用 **`3.6×~24.6×`**；在 `v2.1-preview` 上线策略预路由（`PolicyPreRouter`）并修复 Stage-B 生成上界后，`S1–S12` 单槽降幅提升至 **`62.16%`**（较 `A-fix` 净省 `5.22%`，95% CI `[+0.68%, +11.45%]`），`light / near_saturated / overloaded` 三档五分钟压测的 Stage-B 调用从 `32 / 43 / 54` 次骤降至 **`1 / 3 / 3` 次**（`0` 次误预路由），后台饥饿全部清零，`light` 排空从 `113.9s` 降至 **`5.6s`**，相对 `B0` 的逻辑 Token 降幅从 `-7.5% / +14.9% / +35.3%` 跃升至 **`+66.9% / +71.9% / +78.1%`**（详见 [policy-prerouting-ablation.md](../experiments/policy-prerouting-ablation.md)）。
- **已识别局限与开题后优化重心**：`Qwen3.5-9B` 混合架构在 `vLLM 0.26.0` 中 `528-token` Mamba 缓存页对齐限制了短提示词前缀缓存命中；同时 `v2.1-preview` 消除假性依赖等待后（66 轮合并问答首字中位数降至 `241~748 ms`）暴露出单槽长对话抢占与紧迫提醒 `4~6s` 截止时间的物理冲突（最终召回 `95.37%`，按时召回 `60.65%`）。开题后将重点研究**基于截止时间剩余裕度（Deadline Slack）的有界让位调度**与自适应长汇总预算。
