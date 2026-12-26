# 课题 5.1 系统架构与算法设计方案（`1.0` / `v1.0.0` Go + Python 双栈正式版 RFC）

**面向低并发模型的 Go + Python 双栈事件驱动 Personal Agent 运行时、流式评测基准与时点记忆边界（ModelScope AIHT2027 · 课题 5.1）**

> **统一核心研究问题**：
> 模型同时只能服务 `1`（至多 `2`）个推理请求时，当后台正在处理事件而用户对话、新信号和规则变更同时到达，系统如何决定**哪些事件值得唤醒模型、哪些事项状态需要更新、被打断的任务该续写/重算/作废，并防止真正紧迫且有效的提醒被单槽挤迟到**？
>
> **双栈架构详解（Go 控制/数据面 + Python AI Agent 面）**：[go-python-dualstack.md](../architecture/go-python-dualstack.md) ｜ **一页纸中文 Proposal PDF**：[ModelScope_5.1_一页技术方案.pdf](ModelScope_5.1_一页技术方案.pdf)

---

## 1. 三个相互支撑的项目方向与上游分工边界

本项目围绕上述统一研究问题在一个仓库内构建三项相互支撑的成果（严格区分各自真实完成状态）：

| 方向 | 本轮（`v2.2`）实际交付与成熟度 | 对应核心代码 / 文档 |
|---|---|---|
| **1. Personal Agent Runtime** | **原型已实现 · 完成 `Qwen/Qwen3.5-9B` 真机配对实测**：三模态粗细粒度接入、独立集风险校准门控、`PolicyPreRouter`、按事项独立时间水位线与五动作恢复，以及 `v2.2` 单变量新增的**紧急事项短提醒通道（`--urgent-short-path`）** | `src/pa/` · [demo_v22_replay.py](../../scripts/demo_v22_replay.py) |
| **2. PA-StreamBench (v0.1)** | **基准初版已发布 · 分层推进**：受控三模态回归/盲测/参数化集 + `AmI 2018` / `GroupAssistBench` / `PITCH` 公开数据适配器、显式 `UNSCORED` 路径、冻结挑战探针 `challenge_v1` 与离线个人采集工作台 `tools/diary.html`（12.26–01.09 执行个人 14 天试点） | [src/pa/streambench.py](../../src/pa/streambench.py) · [pa-streambench-datacard.md](../benchmarks/pa-streambench-datacard.md) · [tools/diary.html](../../tools/diary.html) |
| **3. Personal Agent Memory** | **最小只读上下文接口已实现并单测 · 跨天记忆规划中**：复用 SQLite 事项/规则版本账本，提供按 `(owner, scope, as_of_ms, budget)` 隔离读取且不覆盖历史时点真值的 `ReadOnlyMemoryView`；跨天演化与 OpenViking 后端列为开题后工作 | [src/pa/memory.py](../../src/pa/memory.py) · [personal-agent-memory-design.md](../architecture/personal-agent-memory-design.md) |

### 1.1 与 `Linger`、`PolyStrata` 及 `OpenViking / SuperAgent` 的分工关系
- **与出题方 `Linger` / `PolyStrata` 的边界**：`Linger`（`docs/model-scheduling.md`）已在助理框架侧实现后台停止信号、确认释放、重新入队、`max(1, hard-1)` 槽位保留与固定窗口 `EventSettle`；`PolyStrata` 提供引擎侧解码时间片调度。本仓库不重复包装上述底层能力，而是作为**模型无关的 Python 业务状态有效性调度层**，通过显式 `BackendCapabilities` 适配任意 OpenAI 兼容推理服务。
- **借鉴 `OpenViking` 与 `SuperAgent` 的职责解耦**：借鉴 `OpenViking` 管上下文证据、`SuperAgent` 管消息接入/门控唤醒/发送时效栅栏（`Archive-First` 先归档证据再决定是否唤醒，`Freshness Fence` 发送前按事项与策略版本复核，以及为每条合并或静默事件保留完整 `event_decisions` 决策链）。本轮不额外部署 SuperAgent 服务或向量库，保持零外部数据库依赖。

---

## 2. 三类信号来源（区分回放流与真实采集）及统一事件格式

1. **办公 IM / 系统消息（文本模态 `.jsonl`）**：
   - *已完成*：受控多场景异步消息流回放，以及腾讯 `GroupAssistBench`（严格字节级截断 `turn < min(cut_idx)` 群聊前缀）映射到 `AmI 2018` / `PITCH` 真实通知时间轴的半合成流接入；
   - *后续试点*：个人真实消息通知脱敏采集通过离线本地页面 `tools/diary.html` 在 12.26–01.09 试点窗口执行，不在本轮直连私人社交账号。
2. **本机窗口截图 / 系统状态（图像模态 `.png`）**：
   - *已完成*：Tier-1 SHA-256 像素帧哈希去重 → Tier-2 本机 `Apple Vision`（Linux 回退跨平台 OCR）文本差分 → Tier-3 低置信度（`< 0.82`）数字/代码行 `2.2×` Lanczos 裁剪重验；
   - *后续试点*：后台定时窗口采样已纳入个人 14 天试点脚本计划。
3. **外接麦克风 / 手机语音留言（音频模态 `.wav`）**：
   - *已完成*：16kHz 单声道 RMS VAD 静音门控 + 本地 `whisper.cpp`（零测试实体提示词）+ **`v2.2` 短音频（`< 6s` 且词元最低置信度 `< 0.30`）按比例 `--audio-ctx` 有界二次重验**，向运行时透传 `confidence` 与 `asr_min_confidence`；
   - *后续开题*：外接麦克风实时流式录音采集与端侧常驻评测。
4. **统一防泄漏事件格式（`SignalEnvelope` & `ChatTurn`）**：
   - 所有输入统一规范化为 `SignalEnvelope(event_id, source, modality, event_time_ms, arrival_ms, payload/extracted_text, confidence, evidence_ref)`；在进入任何大模型提示词前，原始 `event_id` 与文件名均单向映射为单轮不透明别名（`ev#001`、`ref#001`），运行时物理隔离 `gold.json` 与离线标注字段。

---

## 3. 系统总体架构与低并发调度流水线（`v2.2`）

```mermaid
flowchart LR
    subgraph In["1. 三模态输入与先归档感知 (Archive-First)"]
        S1["IM/公开群聊流 (.jsonl)"]
        S2["窗口截图 (.png)\nSHA-256 + OCR + 2.2x ROI"]
        S3["语音 (.wav)\nVAD + whisper.cpp + 短音频低置信重验"]
        OP["不透明别名与证据归档\n(ev#001 / ref#001, confidence)"]
        S1 & S2 & S3 --> OP
    end

    subgraph Gate["2. 风险校准门控与策略预路由"]
        CRC["独立标注集 C1–C6 (N=216) 校准\n固定丢弃线 τ_drop 解耦动态 τ_defer(ρ_t)"]
        PR["PolicyPreRouter (--policy-prerouting)\n免打扰期高置信无告警/无反转/无冲突消息\n跳过 Stage-B 直入汇总与问答快照"]
    end

    subgraph State["3. 版本化事项状态、短提醒与只读记忆"]
        RED["按事项独立 event_time_ms 水位线\n通用地点结构保护 · 取消后重开 · 同名消歧"]
        SHORT["紧急短提醒通道 (--urgent-short-path, v2.2)\n在线急事 + 高置信完整事实 + 单槽忙时\n先经 Outbox 复核推送确定性短提醒"]
        MEM["ReadOnlyMemoryView (pa.memory)\n按 (owner, scope, as_of_ms, budget) 隔离只读"]
    end

    subgraph Sched["4. 按依赖抢占、五动作恢复与时效栅栏"]
        GW["PriorityModelGateway (C=1..2)\n无关 Chat 0ms 直通 · 关联 Chat 有界等待\nPrefill/Decode socket 异步中断"]
        CTRL["VersionAwareRecoveryController\nRESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        OUT["SQLite (WAL, run_id 分区)\nverify_and_deliver 发送前二次复核"]
        GW <--> CTRL
    end

    OP --> CRC -- "≥ τ_drop" --> PR
    PR -- "安全免打扰分流" --> RED
    PR -- "需语义提取或低置信" --> GW
    RED --> SHORT --> OUT
    RED --> MEM & GW
    CHAT["用户实时 Chat\n(问答 & 自然语言改规则)"] --> PR & RED & GW & OUT
    GW --> LLM["Qwen/Qwen3.5-9B\nvLLM (C=1..2)"] --> OUT
```

### 3.1 `v2.2` 唯一新增调度变量：紧急事项短提醒通道（`enable_urgent_short_path`）
- **设计动机**：`v2.1` 消除假性依赖等待后，单槽 `C=1` 被长对话回答或前序语义提取占用 `3~8 秒` 时，已提取出完整结构化事实的急事仍需排队等待大模型润色通知文案，导致 `S1–S12` 出现 `42/84` 次迟到。
- **纯在线触发边界**：仅当满足 ① 在线 `PolicyRule` 路由为即时 `notify` 且命中紧急告警或紧迫关注事项；② 已到达证据具备高置信度（`confidence >= 0.82`）及完整可行动结构化事实（事项主体 + 明确时间/地点或故障状态，且无跨源冲突、非促销广告）；③ 单槽模型网关当前处于繁忙排队状态时，才通过确定性短模板先行组装提醒，并同样走 `commit_matter_and_outbox` 与 `verify_and_deliver` 版本/幂等复核送达。
- **反作弊与防重复承诺**：严禁读取 `gold.json`、`delivery_deadline_ms`、`trace_id` 或未来事件；先行送达后不再重复推送同版本完整润色通知，仅在后续事实发生实质变更或撤销时发送 `[更正]`，并在账本中将 `short_urgent_triggered_count` 与旧版失败兜底 `fallback_template_count` 严格分列。

---

## 4. 对照基线、验收指标与 `v2.2` 真机实测摘要（319 轮，`Mock=0`）

完整硬件披露、双分母数据与配对 Bootstrap 置信区间详见 [v22-upgrade-report.md](../experiments/v22-upgrade-report.md)（历史 `v2.0` 940 轮与 `v2.1` 98 轮分别保留于 [v2-final-report.md](../experiments/v2-final-report.md) 与 [policy-prerouting-ablation.md](../experiments/policy-prerouting-ablation.md)）：

- **`S1–S12` 混合全集（180 轮 = 5 方案 × 12 轨迹 × 3 种子，84 次关键机会）**：同批 `B0 = 150,834` Token → `A-preroute = 54,347`（省 `63.97%`）→ **`A-short = 46,594`（省 `69.11%`，较 `A-preroute` 单变量净省 `14.27%`，95% 场景簇 CI `[+4.82%, +21.73%]`；其中 `S1+S8` 洪峰省 `89.59%`）**；最终关键召回宏平均 **`96.53%`**（微平均 `78/84 = 92.86%`），按时关键召回升至 **`88.19%`**（微平均 **`72/84 = 85.71%`**，迟到从 `v2.1` 的 `42` 项压至 `6` 项），汇总召回 **`100.00%`（`21/21`）**，66 轮合并问答 TTFT P50 **`398.0 ms`**。
- **原 `0/12` 的 8 条正负配对低冗余补测（`p001..p059`，真实 `whisper.cpp` + Apple Vision，40 轮）**：`A-short` 较同批 `B0` 节省 **`82.47%`** Token（`82,364 → 14,441`）；未改原评分器下提醒从 `0/12` 升至 **`7/12`（全按时）**，对称空格规范诊断列下提醒最终召回、按时召回与问答准确率均达 **`12/12`、`12/12` 与 `8/8 (100.0%)`**（追平 Oracle ASR 诊断上限）。
- **公开半合成 5 分钟原速窗口（12 轮，`UNSCORED`）与三档 5 分钟持续压测（15 轮，41 次关键机会）**：公开三窗 `A-preroute` 较同批 `B0` 省 **`68.49%`** Token（P90 省 **`80.66%`**）、饥饿 `0`；三档压测 `A-short` 合计省 **`78.19%`**（`light 72.62% / near 76.61% / overloaded 80.29%`），调用从 `743` 次降至 **`48` 次**，双口径均达成 **`41/41 (100.0%)` 按时关键召回与 `0` 误打扰**。
- **未达标差距与开题后计划**：含零冗余反例的 `S1–S12` 混合全集目前为 `69.11%`（距 `80%` 目标差 `10.89` 个百分点），且急事中途撤销时提前短提醒会带来需事后 `[更正]` 的折中打扰。开题后将按计划完成 **12.26–01.09 个人 14 天真实多模态试点（01.02 冻结代码，后 7 天独立盲测）**、基于截止期剩余裕度（Deadline Slack）的有界让位调度以及端侧 `llama.cpp / PolyStrata` 与实时麦克风实测。
