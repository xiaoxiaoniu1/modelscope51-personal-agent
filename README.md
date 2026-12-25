# modelscope51-personal-agent

**面向低并发模型的事件驱动 Personal Agent 运行时与高频多模态信号处理评测基准（ModelScope AI 公开赛 2027 · 方向五课题 5.1）**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#14-参考项目论文与许可证)
[![Tests: 195 Passed](https://img.shields.io/badge/pytest-195%20passed-brightgreen.svg)](tests/)
[![Changelog: 历次修改与指标变化](https://img.shields.io/badge/CHANGELOG-%E5%8E%86%E6%AC%A1%E4%BF%AE%E6%94%B9%E4%B8%8E%E6%8C%87%E6%A0%87%E5%8F%98%E5%8C%96-orange.svg)](CHANGELOG.md)

本项目面向个人工作站与端侧设备的低并发推理约束（`concurrency = 1..2`），实现一套**模型无关、无外部数据库服务依赖、可独立 `pip/uv` 安装**的 Python 事件驱动 Personal Agent 运行时（`pa`），以及包含 **120 条已构建轨迹**（其中 114 条含真实 `.png` 截图 + `.wav` 16kHz 语音媒体、6 条为结构化开环压测流，已完成 **40 余条在线大模型真机回放计分**）的公平评测套件。

> **历次代码修改与实验指标变化追踪**：每次迭代“改了哪些代码、解决了什么问题、各项指标怎么变”已完整建档于 **[CHANGELOG.md（版本演进与指标变化总账）](CHANGELOG.md)** 与 **[GitHub Releases](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases)**：
> - **`v1.0-prototype`（`1132ea8`，历史归档）**：跑通三模态与 `Qwen3-4B` `S1–S6` 初版链路；第一轮审计查出提示词泄漏、宽松评分器与 `S6` `5,740 ms` 全局问答阻塞并归档作废。
> - **`v2.0-frozen`（`aaf6132` / 实验码 `3f160f0`）**：全面清除泄漏、重写极性评分器与对称六基线、升级单卡 RTX 3090 + `Qwen/Qwen3.5-9B` 完成 **940 轮真机实验**（单槽 `S1–S12` 逻辑 Token 省 `61.25%`、`S1+S8` 洪峰省 `90.59%`，最终关键召回 `97.22%`），但暴露了 `light` 压测 `113.9s` 排空活锁、关联提问 `5.1s` 假性等待与免打扰期 Stage-B 空耗。
> - **`v2.1-preview`（当前 `main`，实验码 `2955fa8`）**：移除 `turn.related_matters` 离线标注读取、修复假性等待与反饥饿计时，并新增**策略预路由（`PolicyPreRouter`）**；**98 轮真机配对实验**显示：`light` 排空从 **`113.9s` 降至 `5.6s`**，三档五分钟压测后台饥饿从 **`24~38` 次全部清零**、相对 `B0` 降幅提至 **`66.9%~78.1%`**，`S1–S12` 合并问答首字中位数从 **`3,841.5 ms` 降至 `241~748 ms`**、总降幅升至 **`62.16%`**（`0` 次误预路由）。

---

## 1. 项目介绍与真实问题背景

在个人电脑或单张消费级显卡部署本地大模型作为常驻助理时（例如单张 24 GB RTX 3090 运行 `Qwen/Qwen3.5-9B` `bfloat16`，仅权重即占 `16.80 GiB`，单槽在线解码实占 `21,960 MiB / 24,576 MiB`），通常只能开放 `1~2` 个并发槽位。用一条真实时间线即可看清低并发常驻助理的核心困境：

> **10:00** 群聊发消息“上午组会改到 10:30” → **10:01** 用户正在专注写代码，对助手说“**接下来只提醒服务器报错和组会变动，其他群消息晚点汇总**” → **10:02** 群里涌入学术海报与十余条“收到 / +1”，同时语音留言说“刚才 10:30 作废，组会还是按原定 10:00 开” → **10:03** 终端截图弹出服务器 `OOM` 故障（需穿透免打扰立即告警），与此同时用户插话追问“**组会到底几点开？**”

在此过程中，传统逐条直推（`B0`）或静态固定时间窗合批（`B2`）面临三项矛盾：
1. **单槽排队阻塞**：后台通知或摘要占着唯一槽位时，用户提问被迫排队数秒至十余秒；若用全局锁等待后台更新，连无关提问也会被误堵。
2. **跨模态反转与无效模型唤醒**：免打扰期间明确无关的海报和附和若仍逐条进入语义提取，既浪费逻辑 Token 又挤占紧迫告警槽位；而跨设备乱序迟到的旧截图若无事件时间水位线保护，还会把新状态回滚成旧值。
3. **中断后的业务状态失配**：后台任务被用户插话打断后，在等待重获槽位期间，原事项可能已被语音撤销或被新免打扰规则改判为晚点汇总——盲目续写旧草稿既浪费算力又会产生误打扰。

---

## 2. 官方赛题对应关系与上游能力边界

围绕魔搭 AI 公开赛 2027 课题 5.1《低并发模型下的事件驱动 Personal Agent 框架与高频信号处理》，本项目在系统研读出题方开源仓库 [simplexai-labs/linger](https://github.com/simplexai-labs/linger)（`docs/model-scheduling.md`）与 [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) 后明确能力边界，不将上游已有机制包装为首创：

| 赛题核心要求 / 维度 | 上游 `Linger` / `PolyStrata` 已有基础 | 本项目（`modelscope51-personal-agent`）的实现与增量探索 |
|---|---|---|
| **低并发让位与后台调度** | `Linger` 已具备后台停止信号、确认释放、重新入队、`max(1, hard-1)` 槽位保留与固定 `EventSettle`；`PolyStrata` 具备引擎侧解码时间片调度。 | 作为模型无关的 Python 客户端/运行时层，通过显式 `BackendCapabilities` 对接任意 OpenAI 兼容服务端；实现覆盖 `Prefill` 与解码阶段的异步套接字中断（`socket.SHUT_RDWR`）、四阶段抢占记账及反饥饿老化保护。 |
| **高频多模态信号降噪** | 规则或固定时间窗去重合并。 | 三模态输入（`.jsonl` + `.png` 粗细粒度 OCR + `.wav` 本地 `whisper.cpp`）+ **独立人工标注集校准的风险唤醒门控** + **`v2.1` 策略预路由（`PolicyPreRouter`）**，在免打扰期安全跳过无关消息的 Stage-B 模型调用。 |
| **状态一致性与动态策略** | 通道级消息汇聚。 | **按事项独立 `event_time_ms` 水位线的版本化状态管理**（支持同批修改/取消/重开、同名消歧）+ **带成功/失败极性谓词与 TTL 的对话策略引擎** + **Outbox 投递前二次核验**。 |
| **中断恢复与非阻塞问答** | 释放槽位后重新排队或底层透明续跑。 | **业务状态有效性感知的五动作恢复（`RESUME / RESTART / DISCARD / REROUTE / CORRECT`）** + **纯在线文本推断的按事项依赖前台等待**（无关提问 `0 ms` 直通，不读取任何离线测试标注）。 |

*(注：本评测中的 `B2 (custom_window)` 明确定义为**自建固定窗口合批 + 精确去重 + 前台优先基线**，非 `Linger` 原生代码实测。)*

---

## 3. 最新系统架构图（`v2.1-preview`）

```mermaid
flowchart TB
    subgraph P["1. 多模态输入与本地粗细粒度感知 (pa.perception)"]
        M1["事件与通知流 (.jsonl)"]
        M2["屏幕截图 (.png)\nTier-1 SHA-256 帧哈希 → Tier-2 本地 OCR\n→ Tier-3 低置信度 (<0.82) 2.2x Lanczos ROI 重验"]
        M3["16kHz 语音 (.wav)\nRMS VAD 静音门控 → 本地 whisper.cpp"]
        ALIAS["防泄漏不透明别名隔离\nev#001 / ref#001 (屏除原始 ID 与文件名)"]
        M1 & M2 & M3 --> ALIAS
    end

    subgraph G["2. 风险校准唤醒门控与策略预路由 (pa.wake_gate / pa.scheduler)"]
        WG["8 维通用结构与图特征 (<1 ms)\n独立校准集 (C1-C6, N=216) 固定丢弃线 τ_drop\n解耦实时负载延后线 τ_defer(ρ_t)"]
        PR["PolicyPreRouter (enable_policy_prerouting)\n免打扰期无告警/无极性反转/无跨模态冲突的普通消息\n跳过即时 Stage-B 提取 → 保留完整证据链入汇总与问答快照"]
    end

    subgraph S["3. 版本化事项状态与动态语义策略 (pa.reducer / pa.semantic / pa.policy)"]
        STGB["Stage-B 受约束语义提取 (Guided-JSON)\n容量超限自动切片 · 有界生成防活锁"]
        RED["版本化事项状态归约\n按事项独立 event_time_ms 水位线 · 取消后重开 · 同名消歧"]
        POL["对话策略引擎 (PolicyRule)\n主题 + 极性条件 (如仅 CI 失败提醒) + TTL 到期回退 + 预路由动态补验"]
        DEP["纯在线文本依赖推断 (_wait_dependencies)\n无关提问 0 ms 直通 · 关联在途 Stage-B 优先级继承有界等待"]
    end

    subgraph R["4. 低并发抢占网关、五动作恢复与 Outbox (pa.model / pa.store)"]
        GW["PriorityModelGateway (concurrency = 1..2)\nPrefill/Decode 异步 socket 中断 · 保留原始排队时间戳防饥饿"]
        REC["VersionAwareRecoveryController\nhard_expires_at_ms 硬过期核验\nRESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        DB["SQLite (WAL, run_id 严格分区)\n单事务提交事项版本与 Outbox · 投递前二次核验 (matter_rev, policy_rev)"]
        GW <--> REC
    end

    ALIAS --> WG
    WG -- "s < τ_drop" --> FOLD["零模型调用折叠"]
    WG -- "s ≥ τ_drop" --> PR
    PR -- "安全命中免打扰默认路由" --> RED
    PR -- "含关注词/告警/反转/歧义" --> STGB --> RED
    CHAT["用户实时 Chat"] --> POL & DEP
    POL --> PR & RED & REC & DB
    RED & DEP --> GW --> LLM["OpenAI 兼容低并发推理服务\n(Qwen/Qwen3.5-9B · vLLM --max-num-seqs 1..2)"]
    LLM --> DB --> OUT["即时通知 / [更正] 通知 / 到期汇总 / 实时问答回复"]
```

---

## 4. 多模态感知与防泄漏事件处理（`src/pa/perception.py`）

- **粗细粒度三级视觉感知**：Tier-1 像素 SHA-256 哈希跳过静止截图；Tier-2 调用本地 OCR 并做归一化文本差分；Tier-3 仅在含数字/代码的局部行置信度 `< 0.82` 时执行 **2.2× Lanczos 裁剪重验**（单变量消融证实关闭 ROI 重验会使关键召回下降 `8.33` 个百分点）。
- **零提示词语音转写**：16kHz 单声道 RMS 静音门控配合本地 `whisper.cpp`，默认 `WHISPER_INITIAL_PROMPT = ""` 且关闭来源 `urgent_hint` 先验，杜绝测试集实体词预埋。
- **严格真值与在线字段隔离**：所有原始 `event_id` 与文件名均替换为单轮不透明别名（`ev#001`、`ref#001`）；运行时物理隔离 `gold.json`，且**不读取评测集 `chat.jsonl` 中的 `related_matters` 或 `query_kind` 标注**。

---

## 5. 基于保形方法探索的风险校准唤醒门控（`src/pa/wake_gate.py`）

- 基于与开发/盲测集零模板重叠的独立人工标注校准集 `C1–C6`（`216` 条事件：`72` 正例 / `144` 负例），按有限样本阶数 $k_{\max} = \lfloor \alpha(m+1)-1 \rfloor$ 校准固定丢弃阈值 $\hat{\tau}_{0.03} = 0.73502$（持久化于 `benchmarks/calibration/wake_gate_calibration.json`）；当正例数不足以支撑目标风险（$k_{\max} < 0$，如 $\alpha = 0.01$）时自动回退至 $\hat{\tau} = 0.0$ 保守全放行。
- 固定永久丢弃线 $\hat{\tau}_{\alpha}$ 与实时槽位负载驱动的延后汇总线 $\tau_{\text{defer}}(\hat{\rho}_t)$ 严格解耦；鉴于在线分布可能存在漂移，本模块定位为经验风险校准门控，不宣称任意分布下的理论硬保证。

---

## 6. 版本化事项管理与动态语义策略（`src/pa/reducer.py`、`src/pa/policy.py`、`src/pa/store.py`）

- **逐事项事件时间水位线与因果演进**：每条提取操作绑定精确 `source_event_ids`，独立维护 `last_event_time_ms` 阻止乱序迟到旧事件覆盖新状态；按事件时间序处理“取消后明确重开（`CANCELLED → REOPENED`）”与同名不同实体消歧。
- **极性条件规则与 Outbox 二次复核**：自然语言策略支持成功/失败极性谓词（如“仅 GitHub CI 失败时提醒，CI 成功归入汇总”）、显式撤销免打扰与 TTL 到期回退；SQLite（WAL）全部 8 张表按 `run_id` 分区隔离，在可见投递前原子复核 `(matter_rev, policy_rev)`。

---

## 7. 业务有效性感知的抢占恢复与按依赖问答（`src/pa/model.py`、`src/pa/scheduler.py`）

- **五动作恢复控制器（`VersionAwareRecoveryController`）**：区分硬过期时间 `hard_expires_at_ms`（优先 `DISCARD`）与软排队目标时限 `deadline_ms`；后台任务被前台打断后重获槽位前核验最新事项与规则版本，动态执行 `RESUME`、`RESTART`、`DISCARD`、`REROUTE` 或 `CORRECT`（Guided-JSON 自动回退 `RESTART` 保证语法合法，多次被抢占未完成请求标记 `incomplete_aborted` 禁止伪装完整结果）。
- **纯在线依赖等待与优先级继承**：仅跟踪真正修改状态的异步 Stage-B 提取批次（不误等状态已落盘的通知文案润色任务）；关联提问命中在途 Stage-B 时向网关传递优先级继承，超时则显式注入不确定性声明绝不把旧快照冒充最新终态。

---

## 8. `v2.1-preview` 新增机制：策略预路由（`PolicyPreRouter`）

通过独立配置开关 `enable_policy_prerouting`（CLI `--policy-prerouting`）控制：在免打扰或选择性关注规则生效期，对确认无告警词、无否定/取消/更正反转、无关注主题词根、不涉及已有活跃事项、无跨模态冲突且感知置信度 `>= 0.82` 的普通消息，**跳过即时 Stage-B Guided-JSON 模型调用**，保留完整来源证据写入 `PreRoutedItem`、延后汇总缓冲与前台问答可见快照；一旦用户修改/撤销免打扰规则，立即自动重判补发并完整记入逻辑 Token 账本。

---

## 9. 模型、硬件配置与公平记账口径

- **主实验硬件与模型**：单张 **NVIDIA GeForce RTX 3090（24 GB）** + **`Qwen/Qwen3.5-9B`** + **`vLLM 0.26.0`**（`bfloat16`，`TP=1`，`--language-model-only --max-model-len 8192 --enable-prefix-caching --enforce-eager`，`temperature=0.0`，`enable_thinking=false`），聚焦 `concurrency = 1`（`--max-num-seqs 1`）与 `concurrency = 2`（`--max-num-seqs 2`）。
- **对称条件与完整逻辑 Token 主指标**：所有基线共享同一感知输入、`initial_matters`、`max_context_tokens = 600` 问答预算（`max_tokens = 220`）与到期汇总义务（`max_tokens = 128`）；主指标 **`All Logical Tokens`** 累加全部请求与尝试（含被中断半截请求的本地估算 Token、重算、续写、补发与排空），绝不单方面扣除缓存（`vLLM 0.26.0` 在 `Qwen3.5-9B` `528-token` Mamba `align` 页模式下未在 SSE 流回填逐请求 `cached_tokens`，报告统一记为 `N/A`）。

---

## 10. 完整主实验与 `v2.1-preview` 针对性实验结果

详细原始账本与置信区间分别见 [docs/experiments/v2-final-report.md](docs/experiments/v2-final-report.md)（冻结 `v2` 共 **940 次**真机运行：`c=1` 主实验 216 + `c=2` 216 + 16 变体消融 192 + 参数化 72 + 抢占微基准 232 + 压测 12）与 [docs/experiments/policy-prerouting-ablation.md](docs/experiments/policy-prerouting-ablation.md)（`v2.1-preview` 新增 **98 次**真机配对运行，**两组版本严格分列，不混合汇总**）：

### 10.1 `S1–S12` 开发与盲测全集对照（每方案 36 轮 = 12 轨迹 × 3 随机种子）

| 版本与方案 (`concurrency`) | 全集逻辑 Token | 相对 `B0` 降幅 (`S1–S12`) | `S1+S8` 洪峰降幅 | Stage-B 调用 (`Token`) | 最终关键召回 (`n=36`) | 按时关键召回 (`n=36`) | 误打扰总计 (`36` 轮) | 问答准确率 (`n=33`) | 汇总召回 (`n=21`) | 轨迹 TTFT P50 均值 / 合并逐轮 P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` · `c=1` `B0 (direct)` | `151,467` | `0.00%` | `0.00%` | `0` (`0`) | `83.33%` | `73.61%` | `63` (`1.75`) | `83.33%` | `88.10%` | `8,724.6 / 8,078.5 ms` |
| `v2` · `c=1` `B2 (custom_window)` | `82,872` | `45.29%` | `60.46%` | `0` (`0`) | `60.97%` | `43.06%` | `24` (`0.67`) | `83.33%` | `88.10%` | `1,654.2 / 1,589.0 ms` |
| `v2` · `c=1` `B3 (deterministic_no_crc)` | `44,599` | `70.56%` | `89.92%` | `0` (`0`) | `93.52%` | `85.56%` | `6` (`0.17`) | `86.36%` | `88.10%` | `3,421.3 / 3,385.0 ms` |
| `v2` · `c=1` `A-v2` (`3f160f0`) | `58,699` | `61.25%` | `90.59%` | `27` (`14,260`) | **`97.22%`** | `77.64%` | **`3` (`0.08`)** | **`90.91%`** | `80.95%` | `3,505.6 / 3,841.5 ms` |
| `v2` · `c=2` `A-v2` (`3f160f0`) | `52,784` | `65.16%` | `91.34%` | `21` (`10,279`) | **`98.61%`** | **`89.31%`** | `6` (`0.17`) | **`90.91%`** | `80.95%` | `3,212.5 / 2,704.0 ms` |
| `v2.1` · `c=1` `A-fix` (`pre=False`) | `60,478` | `60.07%` | `89.66%` | `25` (`13,265`) | `96.76%` | `62.04%` | `6` (`0.17`) | `83.33%` | `76.19%` | **`1,653.0 / 241.0 ms`** |
| **`v2.1` · `c=1` `A-preroute` (`pre=True`)** | **`57,320`** | **`62.16%`** | **`89.66%`** | **`18` (`10,578`)** | **`95.37%`** | `60.65%` | `6` (`0.17`) | **`86.36%`** | **`80.95%`** | **`1,700.8 / 747.5 ms`** |

- 在 `S1–S12` 上，`A-preroute` 较同代码基线 `A-fix` 净节省 **`5.22%`** 逻辑 Token（95% Bootstrap CI `[+0.68%, +11.45%]`）、减少 `41.0%` 抢占重算 Token（`S2` 单场景节省 `37.2%` 且按时召回从 `A-v2` 的 `0%` 升至 `100%`）；同时消除假性等待后暴露出单槽长对话抢占（合并 TTFT P50 `3,841.5 → 241~748 ms`）与紧迫提醒 `4~6s` 截止时间的真实权衡（见第 11 节）。

### 10.2 `v2.1-preview` 五分钟持续开环压测与双极性参数化消融（单槽 `concurrency = 1`）

| 持续压测 / 参数化集 | `B0` 逻辑 Token | `A-fix` (`pre=False`) Token / Stage-B / 饥饿 | **`A-preroute` (`pre=True`) Token / Stage-B / 饥饿** | `A-preroute` 相对 `A-fix` / 相对 `B0` 降幅 | 误预路由 / 排空耗时 (`A-v2 → A-preroute`) |
|---|---:|---|---|---|---:|
| **`light`（300s, 75 事件 + 10 对话）** | `23,748` | `30,774` / `32` 次 / `2` 次 | **`7,863` / `1` 次 / `0` 次** | **省 `74.4%` / 较 `B0` 省 `66.9%`** | `0` 次 / **`113,887 → 5,634 ms`** |
| **`near_saturated`（300s, 210 事件 + 15 对话）** | `58,012` | `53,147` / `43` 次 / `11` 次 | **`16,293` / `3` 次 / `0` 次** | **省 `69.3%` / 较 `B0` 省 `71.9%`** | `0` 次 / `5,542 → 5,452 ms` |
| **`overloaded`（300s, 420 事件 + 19 对话）** | `106,846` | `76,441` / `54` 次 / `27` 次 | **`23,403` / `3` 次 / `0` 次** | **省 `69.4%` / 较 `B0` 省 `78.1%`** | `0` 次 / `6,056 → 7,264 ms` |
| **正负双极性均衡参数化 8 轨迹（0%/35% 低冗余）** | `~82,440` | `20,294` / `20` 次 / `N/A` | **`14,140`（正负各 `7,070`）/ `0` 次** | **省 `30.3%` / 较 `B0` 省 `~82.8%`** | `0` 次（跳过 `144` 事件） |

*(另在 `v2` 的 24 条正向极性参数化分层子集上，`A-v2` 较 `B0` 节省 `78.50%`，按 `0% → 35% → 70% → 90%` 冗余度依次为 `65.96% → 75.69% → 79.21% → 92.63%`，详见 [docs/experiments/v2-final-report.md](docs/experiments/v2-final-report.md)。)*

---

## 11. 消融实验与典型失败案例

完整 16 变体消融（192 轮）、232 次抢占微基准与七类失败案例详见 [docs/experiments/ablation-results.md](docs/experiments/ablation-results.md) 与 [docs/experiments/failure-analysis.md](docs/experiments/failure-analysis.md)：
- **核心单变量消融（12 轨迹配对差值，比率均用百分点 `pp`）**：关闭事项版本管理（`no_matter_versioning`）令误打扰从 `1` 增至 `9` 次、Token 增加 `+14.93%`、按时召回下降 `-16.25 pp`；关闭唤醒门控（`no_wake_gate`）令 Token 增加 `+13.27%`、按时召回下降 `-18.33 pp`；关闭事件时间水位线令按时召回下降 `-11.39 pp`；关闭 Outbox 重判令误打扰增至 `5` 次；在途事项失效时 `version_aware_resume` 较盲目 `prefix_resume` 节省 `52.5%~71.4%` 逻辑 Token。
- **典型失败与尚存局限**：
  1. **混合全集 `S1–S12` 降幅为 `61.25%~62.16%`（尚未在含零冗余五急事反例 `S5` 与短流多实体盲测的混合集上达到 `80%`）**；
  2. **单槽前台立即抢占与紧迫提醒时限冲突**：`v2.1` 消除假性等待后，长对话回答占用单槽 `4.5~8.2s`，使同刻排队的 `S5/S6/S9` 紧迫提醒越过 `4~6s` 截止线（最终召回 `95.37%`，按时召回 `60.65%`）；
  3. **`Qwen3.5-9B` `528-token` 混合注意力缓存页限制短提示词前缀缓存命中**，以及 `S7` 12 条延后通知在固定 `max_tokens = 128` 汇总上限下的尾部截断与中文数字半角空格匹配问题。

---

## 12. 安装、部署与一键复现方法

完整 macOS / Linux 双平台环境配置详见 [docs/experiments/reproduction.md](docs/experiments/reproduction.md)（注：`scripts/mac_vision_ocr.swift` 仅适用于 macOS 原生 `Vision.framework`，干净 Linux 环境请使用 `rapidocr-onnxruntime` / `tesseract` 或自带标准感知缓存回放；离线 `mock` 模式仅用于代码逻辑自检，不代表真实模型性能）：

```bash
# 1. 安装依赖并运行全量 195 项单测与 10 项离线反例门禁（零 GPU 依赖）
uv venv && uv pip install -e ".[dev]"
uv run pytest -v
uv run python scripts/verify_counterexamples.py

# 2. 独立校准集门控校准与离线策略预路由功能演示
uv run pa calibrate --calibration-root benchmarks/calibration
uv run pa replay --trace benchmarks/traces/s2_server_3090_urgent_preempt --policy matter --policy-prerouting

# 3. 连接单槽 vLLM (Qwen/Qwen3.5-9B, --max-num-seqs 1) 运行真机对照实验
uv run python scripts/run_v2_experiments.py \
  --experiment-id reproduce_v21_c1 \
  --traces-root benchmarks/traces benchmarks/blind_test \
  --seeds 51 52 53 --repeats 1 --bootstrap 2000 \
  --backend openai --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 --model qwen3.5-9b \
  --speedup 1.0 --concurrency 1 --alpha 0.03 --policy-prerouting
```

---

## 13. 已知不足与开题后未来工作

1. **基于截止时间剩余裕度（Deadline Slack）的有界让位调度与自适应长汇总**：当后台紧急提醒仅需 `< 40 tokens` 且距截止线不足 `1.5s` 时允许快速发完再切入长对话生成，同时按待汇总条目数动态缩放 `digest` 输出预算，在守住按时召回与汇总完整性的前提下推动混合场景向 `80%` 降幅迈进；
2. **多端侧引擎（`llama.cpp` / `PolyStrata`）横向评测与纯 Transformer 细粒度 Prefix Cache 对照**；
3. **真实系统托盘/Webhook 守护进程与外接麦克风常驻实测**。

---

## 14. 参考项目、论文与许可证

- 出题方参考项目：[simplexai-labs/linger](https://github.com/simplexai-labs/linger) · [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)
- 风险校准参考论文：Angelopoulos et al., *Conformal Risk Control*, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) (ICLR 2024)
- 许可证：本仓库源码与合成多模态评测集采用 [MIT License](LICENSE) 开源（核心 Python 运行时仅依赖标准库与 `Pillow`）。
