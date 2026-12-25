# modelscope51-personal-agent

**面向低并发模型的事件驱动 Personal Agent 运行时、流式评测基准与时点记忆边界（ModelScope AI 公开赛 2027 · 方向五课题 5.1）**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#10-参考项目论文与许可证)
[![Tests: 282 Passed](https://img.shields.io/badge/pytest-282%20passed-brightgreen.svg)](tests/)
[![Demo: 60s Multimodal Replay](https://img.shields.io/badge/Demo-60--90s%203--Modality%20Replay-purple.svg)](#2-6090-秒可复现三模态回放演示demo)
[![Changelog: 历次修改与指标变化](https://img.shields.io/badge/CHANGELOG-%E5%8E%86%E6%AC%A1%E4%BF%AE%E6%94%B9%E4%B8%8E%E6%8C%87%E6%A0%87%E5%8F%98%E5%8C%96-orange.svg)](CHANGELOG.md)

当个人工作站或端侧设备上的本地大模型同时只能处理 `1`（至多 `2`）个请求时，用户正在前台聊天或专注编码，后台却不断涌入群聊消息、窗口截图和语音留言——**如何让用户及时收到真正重要且仍然有效的提醒，同时少花逻辑 Token、少产生过期误打扰？** 围绕这一核心问题，本仓库在单个可独立安装的 Python 项目中同步推进三项相互支撑的成果：**① Personal Agent Runtime**（*已实现原型并完成 `Qwen/Qwen3.5-9B` 真机实测*）、**② PA-StreamBench**（*初版已发布，分层推进受控三模态集、公开真实源半合成流与个人试点工具*）、**③ Personal Agent Memory**（*最小只读时点上下文接口已实现并单测，跨天记忆与 OpenViking 后端处于规划阶段*）。

---

## 1. 核心成果与进展（Three Core Outcomes & Honest Status）

> [!NOTE]
> 以下三项成果均归属于本单一仓库，按本轮（`v2.2`）真实完成度明确区分**已实现实测**、**初版扩充中**与**规划中**，不将尚未接入的跨天长期记忆或个人未采数据包装为现成上线产品。

| 核心成果方向 | 当前真实状态标签 | 本轮已交付内容与代码/文档入口 | 尚未完成 / 下一阶段边界 |
|---|---|---|---|
| **1. Personal Agent Runtime**<br>（低并发事件驱动运行时） | **已实现原型 · 真机实测**<br>（`282` 项测试通过） | 三模态粗细粒度感知（[perception.py](src/pa/perception.py)）、独立集风险校准门控（[wake_gate.py](src/pa/wake_gate.py)）、免打扰策略预路由与紧急短提醒通道（[scheduler.py](src/pa/scheduler.py)）、按事项独立事件时间版本归约（[reducer.py](src/pa/reducer.py)）、五动作抢占恢复（[model.py](src/pa/model.py)）与 `run_id` 隔离 SQLite Outbox（[store.py](src/pa/store.py)） | `S1–S12` 混合全集 Token 降幅为 `69.11%`（距 `80%` 目标差 `10.89 pp`）；外接麦克风流式常驻与 `llama.cpp / PolyStrata` 端侧对比待开题后补齐 |
| **2. PA-StreamBench (v0.1)**<br>（多模态高频流式评测基准） | **初版已发布 · 实测与扩充中** | 受控三模态集（`S1–S12` + 参数化配对集）+ 三源公开数据适配器（[streambench.py](src/pa/streambench.py)：`AmI 2018`、`GroupAssistBench` 前缀、`PITCH`）+ 显式 `UNSCORED` 评分器（[evaluator.py](src/pa/evaluator.py)）+ 6 探针冻结挑战集（[challenge_v1/](benchmarks/streambench/challenge_v1/)）+ 数据卡（[pa-streambench-datacard.md](docs/benchmarks/pa-streambench-datacard.md)）+ 离线采集台（[tools/diary.html](tools/diary.html)） | 第三方原始语料按许可证保留在本地私有目录不入库；**2026-12-26 至 2027-01-09** 执行 14 天个人多模态采集试点（01-02 冻结代码，后 7 天独立留出） |
| **3. Personal Agent Memory**<br>（时点与作用域记忆边界） | **最小只读接口已单测 · 跨天记忆规划中** | 复用 SQLite 事项/策略版本账本实现 `ReadOnlyMemoryView`（[memory.py](src/pa/memory.py)，支持按 `owner`、`scope`、`as_of_ms` 与 Token 预算隔离读取，新消息不篡改历史时点真值）+ 架构设计文档（[personal-agent-memory-design.md](docs/architecture/personal-agent-memory-design.md)） | 本轮不接向量库、不部署独立 SuperAgent 服务、不占用额外 GPU；跨天偏好归纳、冲突遗忘与 OpenViking 后端集成列为开题后工作 |

- **关键导航**：[一页中文技术方案 PDF](docs/proposal/ModelScope_5.1_一页技术方案.pdf) ｜ [完整架构设计 RFC](docs/proposal/proposal.md) ｜ [报名表提案与数字核查表](docs/proposal/registration-proposal.md) ｜ [`v2.2` 319 轮实验报告](docs/experiments/v22-upgrade-report.md) ｜ [失败案例剖析](docs/experiments/failure-analysis.md) ｜ [复现指南](docs/experiments/reproduction.md) ｜ [CHANGELOG 历次指标总账](CHANGELOG.md)

---

## 2. 60–90 秒可复现三模态回放演示（Demo）

演示完整还原单槽冲突故事：用户先设定**“只提醒我面试变化，其他消息晚点汇总”** → 群聊与日历截图（`.png`）先后把面试改到 `14:30` → 语音备忘（`.wav`）再次更新为 `15:30` → 用户中途插话追问时间 → 助手撤销过期的 `14:30` 草稿，**仅送达最新有效版本 `rev=3`（`0` 次误打扰，首字延迟 `98 ms`）**，并在结束时输出完整晚点汇总与 `B0 vs A-short` 双方案对账单（逻辑 Token `2,327 → 781`，省 **`66.44%`**）：

```bash
# 安装依赖（零外部数据库依赖）
uv venv && uv pip install -e ".[dev]"

# 方式 A（推荐，零 GPU 即刻复现）：回放 Qwen/Qwen3.5-9B (vLLM 0.26.0, C=1) 真实落盘账本（默认约 65 秒步进；加 --pace-seconds 0 瞬时输出）
uv run python scripts/demo_v22_replay.py --mode recorded
uv run python scripts/demo_v22_replay.py --mode recorded --pace-seconds 0

# 方式 B（离线规则仿真，明确标注为 Mock） / 方式 C（连接本地或隧道 vLLM 现场实时推理）
uv run python scripts/demo_v22_replay.py --mode mock --pace-seconds 0
uv run python scripts/demo_v22_replay.py --mode live --base-url http://127.0.0.1:18029/v1 --model Qwen/Qwen3.5-9B
```

---

## 3. 系统架构与上游分工边界（`v2.2`）

在研读出题方 [simplexai-labs/linger](https://github.com/simplexai-labs/linger)（后台停止确认、重入队、槽位保留与固定窗口 `EventSettle`）、[simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)（引擎侧解码时间片调度）以及 [volcengine/OpenViking](https://github.com/volcengine/OpenViking)（`OpenViking` 上下文归档与 `SuperAgent` 门控唤醒/发送时效栅栏分工）后，本项目不重复包装上游已有底层能力，而是专注实现**模型无关的业务状态有效性调度层**：

```mermaid
flowchart LR
    subgraph P["1. 三模态输入与先归档感知 (pa.perception)"]
        M1["IM / 公开流 (.jsonl)"]
        M2["本机截图 (.png)\nSHA-256 + OCR + 2.2x ROI"]
        M3["语音 (.wav)\nVAD + whisper.cpp + 短音频低置信重验"]
        AL["防泄漏不透明别名与置信度归档\n(ev#001 / ref#001)"]
        M1 & M2 & M3 --> AL
    end

    subgraph G["2. 校准门控与策略预路由 (pa.wake_gate / pa.policy)"]
        WG["独立集 C1–C6 (N=216) 校准\n固定 τ_drop 解耦动态 τ_defer(ρ_t)"]
        PR["PolicyPreRouter (--policy-prerouting)\n免打扰高置信无冲突消息跳过 Stage-B\n改规则或追问时自动补验"]
    end

    subgraph S["3. 版本化状态、短提醒与只读记忆 (pa.reducer / pa.memory)"]
        RED["按事项独立 event_time_ms 水位线\n通用地点结构保护 · 取消重开 · 同名消歧"]
        SH["紧急短提醒通道 (--urgent-short-path, v2.2)\n在线急事 + 高置信完整事实 + 单槽忙时\n经 Outbox 复核先行投递确定性短提醒"]
        MEM["ReadOnlyMemoryView\n按 (owner, scope, as_of_ms, budget) 隔离只读"]
    end

    subgraph R["4. 按依赖抢占、五动作恢复与 Outbox (pa.model / pa.store)"]
        GW["PriorityModelGateway (C=1..2)\n无关提问 0ms 直通 · 关联提问有界等待\nPrefill/Decode socket 异步中断"]
        RC["VersionAwareRecoveryController\nRESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        DB["SQLite (WAL, run_id 严格分区)\nverify_and_deliver 发送前二次复核"]
        GW <--> RC
    end

    AL --> WG -- "≥ τ_drop" --> PR
    PR -- "安全免打扰分流" --> RED
    PR -- "需语义解析或低置信" --> GW
    RED --> SH --> DB
    RED --> MEM & GW
    CHAT["用户实时 Chat\n(问答 & 自然语言改规则)"] --> PR & RED & GW & DB
    GW --> LLM["OpenAI 兼容低并发服务\n(Qwen/Qwen3.5-9B · vLLM C=1..2)"] --> DB
```

### 核心技术机制要点
1. **防泄漏感知与短语音有界重验**：原始 `event_id` 与文件名均替换为不透明别名（`ev#001 / ref#001`），物理隔离 `gold.json` 与离线 `related_matters` 标签；短于 `6s` 且 `whisper.cpp` 词元最低置信度 `< 0.30` 的音频自动按比例收缩 `--audio-ctx` 做最多一次有界重验，低置信结果禁止被预路由静默吞入汇总。
2. **风险校准唤醒门控 + 策略预路由（`PolicyPreRouter`）**：使用零模板重叠的独立人工标注集 `C1–C6`（`216` 事件，`72` 正例）校准固定丢弃线 $\hat{\tau}_{0.03} = 0.73502$ 并与动态延后线解耦；免打扰期无告警、无否定/取消反转、无关注词（含日程上下位词扩展）且高置信的普通消息跳过 Stage-B 直入汇总缓冲。
3. **版本化事项状态 + `v2.2` 唯一新增调度变量“紧急短提醒通道”（`--urgent-short-path`）**：按事项独立维护 `event_time_ms` 防止乱序旧事件回滚新状态，支持取消后重开与同名消歧；当在线策略判定为急事、结构化事实（主体 + 时间/地点或故障）完整高置信且单槽正忙时，经同事务 Outbox 二次复核先行送达确定性短提醒（严禁读 `gold` 或截止时间标签，不重复发润色长通知，后续事实变更才发 `[更正]`）。
4. **按依赖非阻塞问答 + 五动作业务感知恢复**：纯在线文本推断提问依赖（`S12` 分类准确率 `100%`，无关提问均值 `100.7 ms` 直通）；被打断的后台任务重获槽位前核验 `(matter_rev, policy_rev)` 与硬过期时间，动态执行 `RESUME / RESTART / DISCARD / REROUTE / CORRECT`。

---

## 4. 真机实验结果与版本演进分列（`Qwen/Qwen3.5-9B` · `vLLM 0.26.0` · `Mock=0`）

> [!IMPORTANT]
> **口径隔离与硬件披露**：所有实验主指标均为 **`All Logical Tokens`**（累加信号处理、Stage-B、问答、汇总、被中断尝试、重算与补发，不做单边缓存抵扣）。`v2.0`（940 轮）与 `v2.1-preview`（98 轮）运行于单卡 RTX 3090（`TP=1`）；本轮 **`v2.2`（319 轮，冻结代码 `3d22096`）** 在集群既有 `2×RTX 3090 (TP=2)` 同一 `Qwen/Qwen3.5-9B` 实例上通过客户端网关锁死单并发 `C=1`（服务端核验 `Running <= 1`），**同批轮换重跑了全部五个方案（`B0 / B3 / A-fix / A-preroute / A-short`）**，不同硬件批次严格分列，绝不用旧日志替代同批 `B0`。详尽日志与 12 场景簇配对 Bootstrap 置信区间见 [`docs/experiments/v22-upgrade-report.md`](docs/experiments/v22-upgrade-report.md)。

### 4.1 `v2.2` 同批主实验：`S1–S12` 混合全集（180 轮 = 5 方案 × 12 轨迹 × 3 顺序种子，每组 84 次关键提醒机会）

| 同批方案 (`C=1, speedup=1.0`) | 全集逻辑 Token (较同批 `B0` 降幅 & 95% 簇 CI) | `S1+S8` 洪峰降幅 | 模型调用 (预路由 / 短提醒) | 最终召回：宏平均 (`36`) / 微平均 (`84`) | 按时召回：宏平均 (`36`) / 微平均 (`84`) | 准时 / 迟到 / 漏报 | 误打扰 (`36` 轮) | QA 准确率 (`n=33`) / 汇总 (`n=21`) | 合并 66 轮 TTFT P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0 (direct)` | `150,834` (`0.00%`) | `0.00%` (`51,195`) | `621` (`0 / 0`) | `83.33%` / `75/84 (89.3%)` | `73.61%` / `70/84 (83.3%)` | `70 / 5 / 9` | `65` (`1.81`) | `78.79%` / `95.24%` | `3,910.0 / 63,448.8 ms` |
| `B3 (deterministic_no_crc)` | `42,065` (**`72.11%`** `[56.8%, 81.9%]`) | `90.10%` (`5,067`) | `189` (`0 / 0`) | `88.19%` / `72/84 (85.7%)` | `75.69%` / `62/84 (73.8%)` | `62 / 10 / 12` | `12` (`0.33`) | `87.88%` / `100.0%` | `524.0 / 10,704.8 ms` |
| `A-fix` (`pre=False, short=False`) | `54,683` (`63.75%` `[43.5%, 77.5%]`) | `89.60%` (`5,322`) | `229` (`0 / 0`) | **`96.53%`** / **`78/84 (92.9%)`** | `82.36%` / `65/84 (77.4%)` | `65 / 13 / 6` | **`9` (`0.25`)** | **`92.42%`** / **`100.0%`** | `419.0 / 11,457.0 ms` |
| `A-preroute` (`pre=True, short=False`) | `54,347` (`63.97%` `[44.5%, 78.7%]`) | `89.53%` (`5,362`) | `227` (`6 / 0`) | **`96.53%`** / **`78/84 (92.9%)`** | `86.11%` / `70/84 (83.3%)` | `70 / 8 / 6` | **`9` (`0.25`)** | `89.39%` / **`100.0%`** | `466.5 / 7,237.2 ms` |
| **`A-short` (`pre=True, short=True`)** | **`46,594`** (**`69.11%`** `[55.0%, 80.6%]`) | **`89.59%` (`5,331`)** | **`188` (`6 / 30`)** | **`96.53%`** / **`78/84 (92.9%)`** | **`88.19%`** / **`72/84 (85.7%)`** | **`72 / 6 / 6`** | `12` (`0.33`) | `89.39%` / **`100.0%`** | **`398.0 / 5,827.2 ms`** |

- **单变量验证（`A-short` vs `A-preroute`）**：仅开启 `--urgent-short-path` 即在 `S1–S12` 上额外减少 **`14.27%`** 逻辑 Token（95% 场景簇 Bootstrap CI **`[+4.82%, +21.73%]`**），将零冗余五急事反例 `S5` 的降幅从 `+0.59%` 提至 **`+32.31%`** 且 `15/15` 全部按时送达；同时 `S7` 汇总截断彻底清零（`21/21 = 100%`），`S10` 问答从 `0%` 恢复至 `100%`。

### 4.2 `v2.2` 配对补测、公开原速五分钟窗口、持续压测与冻结挑战集（共 139 轮）

| 评测子集（同批 `C=1`，`speedup=1.0`） | 同批 `B0` Token (`调用`) | `A-preroute` Token (`降幅` / `调用`) | **`A-short` Token (`降幅` / `调用`)** | 原评分器（未改金标）质量结果 | 对称空格规范诊断列 / `UNSCORED` 说明 |
|---|---:|---:|---:|---|---|
| **8 条正负配对低冗余补测 `p001..p059`**<br>（真实 Whisper+OCR，40 轮，12 机会） | `82,364` (`336`) | `15,214` (**`-81.53%`** / `46`) | **`14,441` (`-82.47%` / `42`)** | 提醒从 `v2.1` `0/12` 升至 **`7/12`（全按时）**，误打扰 `68 → 7` | **提醒最终 `12/12`、按时 `12/12`、问答 `8/8 (100%)`**，追平 Oracle ASR 理想转写上限（40 轮，`14,102` tok） |
| **公开半合成 5min 原速窗口 `zh_focus`**<br>（`AmI × GroupAssist`，3/17/29 条，12 轮） | `14,702` (`52`) | **`4,632` (`-68.49%` / `6`)**<br>*(P90 窗省 **`80.66%`**)* | —（四组协议对照） | **显式 `UNSCORED (N/A)`**（无可靠私人提醒真值不强行计分） | 满跑 `300,000 ms` 后排空 `0.79~1.97s`，后台饥饿 `0` 次 |
| **三档 5 分钟持续开环压测**<br>（`light / near / overloaded`，15 轮，41 机会） | `188,722` (`743`) | `46,796` (`-75.20%` / `83`)<br>*(Stage-B `1/2/3` 次)* | **`41,154` (`-78.19%` / `48`)**<br>*(过载档 **`-80.29%`**)* | **`A-short` 最终与按时召回均达 `41/41 (100.0%)`、`0` 误打扰**（`B0` 为 `6/41`、`137` 误打扰） | 空格规范下 `A-preroute` 亦为 `41/41`；35 轮问答 TTFT P50 `2,114 → 255 ms`，排空 `1.87~2.51s`，饥饿 `0` |
| **冻结小型挑战集 `challenge_v1`**<br>（`CH1–CH6` 成对策略与广告反例，30 轮） | `6,437` (`30`) | **`2,246` (`-65.11%` / `11`)** | `2,528` (`-60.73%` / `13`) | 误打扰 `7 → 3`，汇总召回 `2/2 (100%)`，TTFT P50 `3,148 → 112 ms` | 空格规范提醒召回 `4/5 (80%)`、QA `3/3 (100%)`（如实保留 `CH6` 流中切免打扰边界失分） |

*(历史基线归档对照：单卡 `TP=1` 下 `v2.0-frozen` [940 轮，见 `v2-final-report.md`](docs/experiments/v2-final-report.md) `S1–S12` 省 `61.25%`、`c=2` 省 `65.16%`；`v2.1-preview` [98 轮，见 `policy-prerouting-ablation.md`](docs/experiments/policy-prerouting-ablation.md) `S1–S12` 省 `62.16%`、按时微平均 `32/84`；历次演进总表见 [CHANGELOG.md](CHANGELOG.md)。)*

---

## 5. 数据卡、公开源许可证边界与个人采集试点计划

完整统计与防泄漏规范见 **[PA-StreamBench 数据卡](docs/benchmarks/pa-streambench-datacard.md)** 与聚合统计 [public_stats.json](benchmarks/streambench/public_stats.json)：

| 数据分层 | 原始来源与锁定版本 | 许可证 / 公开边界 | 去重后真实规模核验 | 评测用途 |
|---|---|---|---|---|
| **受控三模态套件** | 本项目合成（`S1–S12`、校准集 `C1–C6`、`96` 参数化集、`demo`、`challenge_v1`） | **MIT（随仓开源）** | 旧快照 `153` PNG 含 **`97` 份独立内容哈希**，`115` WAV 含 **`21` 份独立内容哈希**（参数化集复用 2 份底层语音模板，不宣称逐条音频独立） | 端到端回归、单变量消融、反例门禁与可复现 Demo |
| **公开真实通知时间轴** | [AmI 2018 Android Notifications](https://github.com/komis1/ami2018-notifications) (`c133240`) | 公开学术仓库（仅发布转换脚本与聚合分位数，原文不入库） | `14` 名用户、`176,195` 条通知、`19,320` 个非空 300s 窗口（事件数 **P50=`3` / P90=`17` / P95=`29`**） | 真实到达密度建模与五分钟原速窗口时间轴 |
| **公开中文群聊前缀** | [Tencent GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench) (`contexts.json` + `cutoffs.json`) | **CC BY-NC 4.0**（原文及半合成流强制输出至仓库外私有目录，仅入库数值账本） | `189` 个完整群会话，原始字节流级切分严格限制 `turn < min(cut_idx)`，零未来发言或离线答案泄漏 | 中文半合成五分钟原速流成本、排队与排空评测（`UNSCORED`） |
| **公开多方对话时机** | [PITCH](https://github.com/Social-Futures-Lab/pitch) (`6413b59`) | 公开学术仓库（原文不入库） | 按 `conversation_id` 去重后 **`1,250` 段独立英文会话** | 跨语言公开接入验证与主动介入时间窗对照 |
| **个人真实多模态试点** | 本人离线工作台 [tools/diary.html](tools/diary.html) | **私有本地受控**（绝不上传私人原文或未脱敏截图/语音） | **计划于 2026-12-26 至 2027-01-09 采集**（每日 2×30min，**01-02 冻结代码/评分器，01-03~01-09 独立留出盲测**） | 开题阶段真实个人分布验证（当前未开始采集） |

---

## 6. 诚实披露的局限性与失败案例

详见 [docs/experiments/failure-analysis.md](docs/experiments/failure-analysis.md) 与 [docs/review/v21-audit-and-v22-plan.md](docs/review/v21-audit-and-v22-plan.md)：
1. **混合全集尚未达到 `80%` Token 降幅**：在含零冗余五急事反例 `S5` 与短流多轮问答盲测的 `S1–S12` 全集上，`A-short` 逻辑 Token 降幅为 **`69.11%`**（距 `80%` 仍有 `10.89` 个百分点差距；洪峰 `S1+S8` 达 `89.59%`、免打扰配对集达 `82.47%`、过载五分钟压测达 `80.29%`）。
2. **紧急短提醒的提前投递折中**：在 `S10` 中，急事刚到达时 `A-short` 趁模型忙立即发出短提醒使按时召回升至 `100%`，但数秒后上游事件撤销该事项，使每轮多出 `1` 次需事后 `[更正]` 的打扰（36 轮误打扰从 `9` 升至 `12`）。
3. **混合注意力缓存页限制与跨模态无会话 ID 指代**：`Qwen3.5-9B` 在 `vLLM 0.26.0` 下采用 `528-token` Mamba 对齐页，短提示词难以命中服务端页级 Prefix Cache；无共享线索的截图+语音同报同一故障（`S2`）或流中临界时刻切免打扰（`CH6`）仍存在边界失分。

---

## 7. 快速安装、测试门禁与真机复现

macOS / Linux 双平台说明详见 [docs/experiments/reproduction.md](docs/experiments/reproduction.md)（注：`scripts/mac_vision_ocr.swift` 仅适用于 macOS `Vision.framework`，Linux 环境自动回退跨平台 OCR 或使用轨迹固化感知缓存；`--backend mock` 仅用于接线测试，不可替代真机结论）：

```bash
# 1. 运行全量 282 项自动化测试 + 10 项反例门禁 + 防泄漏扫描（零 GPU 依赖）
uv venv && uv pip install -e ".[dev]"
uv run pytest -v
uv run python scripts/verify_counterexamples.py
uv run python scripts/check_pa_51.py .

# 2. 启动可配置单卡 Qwen/Qwen3.5-9B 单槽 vLLM 服务（保留旧 slurm_vllm_single_slot.sh 不动）
# sbatch scripts/slurm_vllm_qwen35_9b_single_slot.sh

# 3. 预览 v2.2 实验批次计划（--dry-run）或复现同批五方案实验
uv run python scripts/run_v22_experiments.py --batch all --dry-run
uv run python scripts/run_v22_experiments.py \
  --batch batch1_core batch2_s1_s12_3rep batch3_stress_300s batch4_challenge_v1 \
  --variants B0 B3 A-fix A-preroute A-short \
  --backend openai --base-url http://127.0.0.1:18029/v1 --model Qwen/Qwen3.5-9B --speedup 1.0
```

---

## 8. 开题后研究计划（Roadmap）

1. **2026-12-26 – 2027-01-09 个人 14 天真实多模态试点**：使用 `tools/diary.html` 每日固定两个 30 分钟窗口记录三类信号与本人事后意愿标注，**2027-01-02 冻结代码、模型、规则与评分器**，**01-03 至 01-09 作为独立留出盲测集**；
2. **基于截止期剩余裕度（Deadline Slack）的有界让位调度与自适应汇总预算**，在不损失按时召回的前提下向混合全集 `80%` 逻辑 Token 降幅推进；
3. **`Personal Agent Memory` 跨天状态演化与 OpenViking 后端对接**，以及 Mac 端侧 `llama.cpp / PolyStrata` 与实时外接麦克风常驻评测。

---

## 9. 参考项目、论文与许可证

- 参考开源项目：[simplexai-labs/linger](https://github.com/simplexai-labs/linger) · [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) · [volcengine/OpenViking](https://github.com/volcengine/OpenViking)
- 公开数据源：[AmI 2018 Notifications](https://github.com/komis1/ami2018-notifications) · [Tencent GroupAssistBench (CC BY-NC 4.0)](https://huggingface.co/datasets/tencent/GroupAssistBench) · [PITCH](https://github.com/Social-Futures-Lab/pitch)
- 风险校准参考论文：Angelopoulos et al., *Conformal Risk Control*, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) (ICLR 2024)
- 许可证：本仓库源码与自建合成评测集采用 [MIT License](LICENSE) 开源（第三方公开数据集严格遵循各自原始许可证且原始语料不随本仓库分发）。
