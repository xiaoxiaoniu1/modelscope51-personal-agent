# modelscope51-personal-agent (1.0)

**Go + Python 双栈低并发事件驱动 Personal Agent 运行时、多模态流式评测基准与时点记忆边界（ModelScope AI 公开赛 2027 · 方向五课题 5.1）**

[![CI](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/actions/workflows/ci.yml)
[![ModelScope Studio: Interactive Demo](https://img.shields.io/badge/ModelScope%20Studio-PA--StreamBench--Studio-ff6a00.svg)](https://modelscope.cn/studios/znwhyxb/PA-StreamBench-Studio)
[![ModelScope Dataset: PA-StreamBench](https://img.shields.io/badge/ModelScope%20Dataset-PA--StreamBench-624aff.svg)](https://modelscope.cn/datasets/znwhyxb/PA-StreamBench)
[![Release: v1.0.1](https://img.shields.io/badge/release-v1.0.1-2ea44f.svg)](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v1.0.1)
[![Go 1.23+](https://img.shields.io/badge/Go-1.23%2B%20Control%2FData%20Plane-00ADD8.svg)](go-daemon/go.mod)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B%20AI%20Agent%20Plane-3776AB.svg)](pyproject.toml)
[![Tests: 464 pytest + Go -race](https://img.shields.io/badge/tests-464%20pytest%20%2B%20Go%20--race-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#9-参考项目论文与许可证)
[![Changelog: 历次修改与指标变化](https://img.shields.io/badge/CHANGELOG-%E5%8E%86%E6%AC%A1%E4%BF%AE%E6%94%B9%E4%B8%8E%E6%8C%87%E6%A0%87%E5%8F%98%E5%8C%96-orange.svg)](CHANGELOG.md)

当个人工作站或端侧设备上的本地大模型同时只能处理 `1`（至多 `2`）个请求时，用户正在前台聊天或专注编码，后台却不断涌入群聊消息、窗口截图和语音留言——**如何让用户及时收到真正重要且仍然有效的提醒，同时少花逻辑 Token、少产生过期误打扰？**

围绕这一核心问题，**`1.0`（`v1.0.1` 全量实测版）**采用 **Go 后端高并发控制面/数据面（`go-daemon/`，6,000+ 行 Go）+ Python 多模态感知与 AI Agent 语义编排面（`src/pa/`）** 的双栈协同架构，在同一仓库中同步推进三项相互支撑的成果：
1. **Personal Agent Runtime (`Go + Python` 双栈运行时)**：Go 常驻守护进程负责单槽抢占式推理网关（LST 最小堆 + 优先级继承租约 + Aging 防饥饿 + `context.WithCancel` SSE 流式断连 + Prefix KV Cache 续生 + 进槽前新鲜度检查与五动作恢复）及 `run_id` 隔离的 SQLite WAL 事务存储与 CAS Transactional Outbox；Python 层负责三模态粗细粒度感知、独立集保形风险控制（CRC）唤醒门控、免打扰策略预路由、按事项独立时间水位线状态归约与结构化汇总。
2. **PA-StreamBench (`v0.1` 流式评测基准)**：分层整合受控三模态回归/盲测集（`S1–S12` + 参数化配对集）、三源公开数据适配器（`AmI 2018`、`GroupAssistBench` 前缀、`PITCH`）、显式 `UNSCORED` 独立评分器、6 探针冻结挑战集 `challenge_v1` 与离线个人采集工作台 `tools/diary.html`。
3. **Personal Agent Memory (时点一致性只读记忆视图)**：实现按 `(owner, scope, as_of_ms, query_text, token_budget)` 隔离检索的查询感知 `ReadOnlyMemoryView`（`M1`），跨天记忆演化与 OpenViking 后端集成处于开题后规划阶段。

---

## 1. 核心成果与双栈职责总览（1.0 Architecture & Honest Status）

> [!NOTE]
> 以下三项成果均归属于本单一仓库，按 `1.0`（`v1.0.1`）真实完成度明确区分**已实现并完成真机/双栈验证**、**初版扩充中**与**规划中**，绝不将尚未接入的跨天长期记忆或未采个人数据包装成现成功能。

| 核心方向 | `1.0` (`v1.0.1`) 真实状态 | Go 后端控制面 / 数据面 (`go-daemon/`) | Python AI 感知 / Agent 编排面 (`src/pa/`) | 尚未完成 / 下一阶段边界 |
|---|---|---|---|---|
| **1. Personal Agent Runtime**<br>（双栈事件驱动运行时） | **已实现 · 单提交 `578` 轮单卡 3090 Go 引擎全量实测 + 双栈 `-race` 验证**<br>（`464` 项 `pytest` + `5` 个 Go 包 `-race` 全绿 · 云端 Linux CI 实测通过） | 单槽抢占网关（[gateway.go](go-daemon/internal/gateway/gateway.go)、[execute.go](go-daemon/internal/gateway/execute.go)）、SSE 中断与前缀续生（[backend.go](go-daemon/internal/gateway/backend.go)）、进槽前新鲜度与五动作恢复（[recovery.go](go-daemon/internal/gateway/recovery.go)）、SQLite WAL 单事务 Outbox 与 CAS 投递（[store.go](go-daemon/internal/store/store.go)、[commit_verify.go](go-daemon/internal/store/commit_verify.go)）、Unix Socket/TCP 服务（[main.go](go-daemon/cmd/pa-daemon/main.go)） | 三模态粗细粒度感知（[perception.py](src/pa/perception.py)）、CRC 风险校准门控（[wake_gate.py](src/pa/wake_gate.py)）、策略预路由与规则编译（[policy.py](src/pa/policy.py)）、Guided-JSON 提取与版本归约（[semantic.py](src/pa/semantic.py)、[reducer.py](src/pa/reducer.py)）、紧急短提醒与高优排序结构化汇总（[scheduler.py](src/pa/scheduler.py)）、跨栈桥接（[go_bridge.py](src/pa/go_bridge.py)） | 单卡 Go 引擎 `578` 轮（`265` 独立场景/窗口、`6,238` 独立信号）总省 **`77.17%`**：**`96` 条三模态参数化全集省 `81.68%`、三档 5 分钟压测省 `81.48%`（过载档省 `83.94%`）、真实微信私聊 `60` 窗省 `79.75%`、真实 9 群 `74` 窗（`116` 真图+`3` 真语音，`47` 窗 `>=3` 人未裁剪原始间隔）省 `68.62%`**；但含零冗余五急事反例的 `S1–S12` 混合集为 `57.78%~69.11%`；外接麦克风与端侧对比待开题后补齐 |
| **2. PA-StreamBench (v0.1)**<br>（多模态高频流式基准） | **初版已发布 · 已同步开源至 [魔搭社区数据集](https://modelscope.cn/datasets/znwhyxb/PA-StreamBench)** | 通过 `pa-daemon` 原生支持高密度并发压测与 `run_id` 账本物理隔离 | 三源公开数据适配器（[streambench.py](src/pa/streambench.py)）+ 零真值泄漏独立评分器（[evaluator.py](src/pa/evaluator.py)）+ 冻结挑战集（[challenge_v1/](benchmarks/streambench/challenge_v1/)）+ 数据卡（[pa-streambench-datacard.md](docs/benchmarks/pa-streambench-datacard.md)）+ 离线采集台（[tools/diary.html](tools/diary.html)） | 第三方原始语料按许可证保留在仓库外私有目录；**2026-12-26 至 2027-01-09** 执行 14 天个人多模态采集试点 |
| **3. Personal Agent Memory**<br>（时点与作用域记忆边界） | **查询感知只读时点接口已实测 · 跨天记忆规划中** | SQLite 时间点索引查询 `QueryMemoryAsOf`（[memory.go](go-daemon/internal/store/memory.go)） | 查询感知关联事项排序与预算裁剪 `ReadOnlyMemoryView`（[memory.py](src/pa/memory.py)）+ 记忆架构文档（[personal-agent-memory-design.md](docs/architecture/personal-agent-memory-design.md)） | 本版不引入外部向量库或独立 GPU 记忆服务；跨天偏好归纳、冲突遗忘与 OpenViking 后端对接列为开题后工作 |

- **关键文档导航**：[**Go + Python 双栈架构详解**](docs/architecture/go-python-dualstack.md) ｜ [一页中文技术方案 PDF](docs/proposal/ModelScope_5.1_一页技术方案.pdf) ｜ [完整架构设计 RFC](docs/proposal/proposal.md) ｜ [报名表提案与数字核查表](docs/proposal/registration-proposal.md) ｜ [实验报告](docs/experiments/v22-upgrade-report.md) ｜ [失败案例剖析](docs/experiments/failure-analysis.md) ｜ [复现指南](docs/experiments/reproduction.md) ｜ [CHANGELOG 历次指标总账](CHANGELOG.md)

---

## 2. 60–90 秒可复现三模态回放与可视化看板体验（Quick Demo）

> **在线零安装体验**：已上线 [**魔搭创空间交互式可视化回放台 (`PA-StreamBench-Studio`)**](https://modelscope.cn/studios/znwhyxb/PA-StreamBench-Studio)（`Static` 免费 CPU 托管，100% 源自 `Qwen/Qwen3.5-9B` 单卡 RTX 3090 真实落盘账本，`Mock = 0`），浏览器直接点开即可在线查看 6 个三模态场景的真实截图、收听中文语音、拖拽单槽毫秒抢占甘特图（`B0` vs `1.0 Go`）并浏览 578 轮全量榜单与 5 分钟三档压测。

演示还原单槽冲突典型场景：用户设定**“只提醒我面试变化，其他消息晚点汇总”** → 群聊与日历截图（`.png`）先后把面试改到 `14:30` → 语音备忘（`.wav`）再次更新为 `15:30` → 用户中途插话追问时间 → 运行时撤销过期的 `14:30` 草稿，**仅送达最新有效版本 `rev=3`（`0` 次误打扰，首字延迟 `98 ms`）**，并在结束时输出完整晚点汇总与 `B0 vs A` 对账单：

```bash
# 1. 安装 Python 环境并编译 Go 守护进程（仅依赖本机 Go 1.23+ 与 Python 3.11+，零外部数据库服务）
uv venv && uv pip install -e ".[dev]"
(cd go-daemon && go build -o bin/pa-daemon ./cmd/pa-daemon)

# 2. 本地零 GPU 一键启动交互式可视化回放看板（< 20 MB 内存，打开 http://127.0.0.1:7860）
uv run pa dashboard --open

# 3. 命令行零 GPU 即刻回放 Qwen/Qwen3.5-9B (vLLM 0.26.0, C=1) 真实落盘账本
uv run python scripts/demo_v22_replay.py --mode recorded --pace-seconds 0

# 4. 使用 Go 后端引擎 (--runtime-engine go) 运行单场景回放或与直推基线对比（自动拉起 Unix Socket pa-daemon）
uv run pa replay --trace benchmarks/traces/s4_coding_focus_hot_policy --policy matter --runtime-engine go
uv run pa compare --trace benchmarks/traces/s1_lab_meeting_storm --runtime-engine go
```

---

## 3. `1.0` Go + Python 双栈架构与核心机制

在研读出题方 [simplexai-labs/linger](https://github.com/simplexai-labs/linger)（Go 常驻守护进程管理事件入库、停止确认、重入队与槽位保留）、[simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)（引擎侧解码时间片调度）与 [volcengine/OpenViking](https://github.com/volcengine/OpenViking)（`Archive-First` 先归档后唤醒 + `Freshness Fence` 发送前时效栅栏）后，`1.0` 版把**有状态并发控制/事务数据面**下沉到 Go 守护进程，把**多模态感知、统计校准、语义归约与评测**保留在 Python 层（详见 [go-python-dualstack.md](docs/architecture/go-python-dualstack.md)）：

```mermaid
flowchart TB
    subgraph In["1. 多模态高频输入与实时对话"]
        M1["群聊 / 公开流 (.jsonl)"]
        M2["本机窗口截图 (.png)"]
        M3["语音消息 (.wav)"]
        CH["前台用户实时提问 & 自然语言改规则"]
    end

    subgraph Py["2. Python AI 感知与 Agent 语义编排面 (src/pa/)"]
        PERC["三层差分 OCR + VAD/whisper.cpp (perception.py)<br/>短语音低置信有界重验 · 零测试实体提示词"]
        GATE["CRC 保形风险唤醒门控 + 策略预路由 (wake_gate.py / policy.py)<br/>独立校准集 C1–C6 校准 τ_drop · 免打扰安全短路"]
        SEM["Guided-JSON 提取 + 按事项独立时间水位线状态机<br/>(semantic.py / reducer.py: 取消重开 · 同名消歧)"]
        MEM["查询感知时点记忆视图 & 高优排序结构化汇总<br/>(memory.py [M1] · scheduler.py [M3])"]
        BR["跨栈桥接代理 (go_bridge.py)<br/>Unix Domain Socket / Loopback HTTP + NDJSON"]
    end

    subgraph Go["3. Go 后端高并发控制面与事务数据面 (go-daemon/)"]
        SRV["pa-daemon API 服务 (cmd/pa-daemon + internal/server)"]
        GW["单槽抢占式推理网关 (internal/gateway)<br/>container/heap LST + 优先级继承租约 + Aging 防饥饿"]
        REC["进槽前新鲜度栅栏 [M2] & 五动作恢复状态机<br/>RESUME | RESTART | DISCARD | REROUTE | CORRECT"]
        SSE["可中断 OpenAI/vLLM SSE 客户端 (backend.go)<br/>context.WithCancel 断连 + Prefix KV Cache 续生 + 别名脱敏"]
        DB["run_id 隔离 SQLite WAL 事务存储 (internal/store)<br/>writeMu 串行写事务 + CommitMatterAndOutbox + CAS VerifyAndDeliver"]
    end

    M1 & M2 & M3 --> PERC --> GATE --> SEM --> MEM
    CH --> GATE & MEM
    SEM & MEM <--> BR
    BR <-->|"unix:///tmp/pa-*.sock"| SRV
    SRV --> GW --> REC --> SSE --> LLM["OpenAI 兼容低并发推理引擎<br/>Qwen/Qwen3.5-9B · vLLM (C=1..2)"]
    SRV --> DB
    REC <--> DB
```

### 四项核心技术机制
1. **防泄漏多模态感知与不透明别名隔离**：原始 `event_id` 与证据路径进入大模型前统一替换为不透明别名（`ev#001 / ref#001`），Go 网关与 Python 运行时双重校验脱敏，物理隔离 `gold.json` 与离线 `related_matters` 标签；短于 `6s` 且词元最低置信度 `< 0.30` 的音频自动收缩 `--audio-ctx` 做最多一次有界重验。
2. **保形风险校准门控 + 策略预路由（`PolicyPreRouter`）**：基于与评测集零模板重叠的独立校准集 `C1–C6`（`216` 事件，`72` 正例，场景意图标注）校准固定丢弃线 $\hat{\tau}_{0.03} = 0.73502$ 并与动态负载延后线解耦；免打扰期无告警、无否定/取消反转、无关注词且高置信的普通消息直接跳过 Stage-B 归入待汇总缓冲。
3. **版本化事项状态机 + 查询感知时点记忆（`M1`）+ 结构化高优汇总（`M3`）**：按事项独立维护 `event_time_ms` 防止旧消息混批回滚新状态，支持 `cancel -> reopen` 与同名会议消歧；问答上下文由 `ReadOnlyMemoryView` 按问题关键词相关性 + 时间倒序裁剪，避免多事项挤出；晚点汇总采用“高优结构化事项确定性优先排序 + 受限预算 LLM 汇总生成与覆盖复验”，显著提升长流多事项免打扰汇总覆盖率。
4. **Go 单槽抢占网关 + 进槽前新鲜度检查（`M2`）+ 五动作恢复 + CAS Outbox**：Go 网关通过 `context.WithCancel` 支持 Prefill/Decode 全阶段流式中断，并为前台关联提问对特定后台提取批次授予**优先级继承租约（`/gateway/boost`）**；后台任务在**首次进槽执行前**及**被抢占重获槽位前**均核验 `(matter_rev, policy_rev)`，若排队期间用户已开启免打扰或事项已取消则直接 `DISCARD / REROUTE`（**0 模型 Token 消耗**），投递前再经 SQLite `VerifyAndDeliver` 原子复核。

---

## 4. 真机实验结果与双栈对齐验证（`Qwen/Qwen3.5-9B` · `vLLM 0.26.0` · `Mock=0`）

> [!IMPORTANT]
> **严格统计与口径隔离**：主指标统一为 **`All Logical Tokens`**（计入信号判断、Stage-B、策略编译、问答、汇总、被抢占半截流、重算与前缀续写全部尝试，绝不单边抵扣缓存）。不同提交批次与硬件配置严格分列，绝不跨批次拼凑基线，也绝不用离线 `Mock` 仿真替代真机结果。

### 4.1 最新单提交 `M1 + M2 + M3` 真机成对评测（128 轮，`Qwen/Qwen3.5-9B`，`C=1`，`Mock=0`）

对应落盘账本 [`artifacts/experiments/qwen35_9b_v23_m2_m3_eval/`](artifacts/experiments/qwen35_9b_v23_m2_m3_eval/)（单提交 `0ab891f` 同批轮换）：

| 评测批次 (`C=1, speedup=1.0`) | 对比方案 | 逻辑 Token (较同批 `B0` 降幅) | 模型调用 | 原评分器最终召回 / 按时召回 | 准时 / 迟到 / 漏报 | 对称空格规范召回 | 误打扰总数 | QA 准确率 / 汇总召回 (`DigestRecall`) | 问答 TTFT P50 |
|---|---|---:|---:|---|---:|---|---:|---|---:|
| **`S1–S12` 全集单种子成对**<br>（`seed=51`，48 轮，28 次关键机会） | `B0 (direct)`<br>`A-v23-m1` (+时点记忆)<br>`A-v23-m2` (+进槽新鲜度)<br>**`A-v23-m3` (+结构化汇总)** | `52,423` (`0.00%`)<br>`20,596` (`60.71%`)<br>`19,000` (`63.76%`)<br>**`19,366` (`63.06%`)** | `207`<br>`59`<br>`60`<br>**`60`** | `83.33%` / `83.33%` (`25/28`)<br>**`100.0%` / `100.0%` (`28/28`)**<br>**`100.0%` / `100.0%` (`28/28`)**<br>**`100.0%` / `100.0%` (`28/28`)** | `25 / 0 / 3`<br>**`28 / 0 / 0`**<br>**`28 / 0 / 0`**<br>**`28 / 0 / 0`** | `25/28 (89.3%)`<br>**`28/28 (100%)`**<br>**`28/28 (100%)`**<br>**`28/28 (100%)`** | `22`<br>**`1`**<br>**`1`**<br>**`1`** | `71.21%` / `92.86%`<br>**`86.36%` / `100.0%`**<br>**`86.36%` / `100.0%`**<br>**`86.36%` / `100.0%`** | `3,764.0 ms`<br>`792.0 ms`<br>**`618.5 ms`**<br>`726.0 ms` |
| **8 条正负配对低冗余集 `parametric8`**<br>（真实 `whisper.cpp`+OCR，32 轮，12 机会） | `B0 (direct)`<br>`A-v23-m1`<br>`A-v23-m2`<br>**`A-v23-m3`** | `83,047` (`0.00%`)<br>`19,696` (`76.28%`)<br>`20,560` (`75.24%`)<br>**`14,941` (`82.01%`)** | `336`<br>`43`<br>`49`<br>**`48`** | `0.0%` (`0/12`)<br>`75.0%` (`9/12`)<br>`37.5%` (`6/12`)<br>`37.5%` (`6/12`) | `0 / 0 / 12`<br>`9 / 0 / 3`<br>`6 / 0 / 6`<br>`6 / 0 / 6` | `8/12 (66.7%)`<br>`10/12 (83.3%)`<br>**`12/12 (100%)`**<br>**`12/12 (100%)`** | `52`<br>**`2`**<br>`4`<br>`5` | 汇总 `0.0%`<br>汇总 `0.0%`<br>汇总 `0.0%`<br>**汇总 `50.0%`（Oracle ASR 诊断达 `4/4=100%`）** | `16,355.5 ms`<br>`290.5 ms`<br>`226.5 ms`<br>**`235.0 ms`** |
| **冻结挑战集 `challenge_v1`**<br>（`CH01–CH06`，24 轮，5 机会） | `B0 (direct)`<br>`A-v23-m1`<br>**`A-v23-m2` / `A-v23-m3`** | `6,866` (`0.00%`)<br>`2,964` (`56.83%`)<br>**`3,311` (`51.78%`) / `3,425` (`50.12%`)** | `31`<br>`12`<br>**`13`** | `1/5`（未改金标空格）<br>`1/5`<br>`1/5` | `1 / 0 / 4` | `4/5 (80.0%)`<br>`4/5 (80.0%)`<br>**`5/5 (100.0%)`（攻克 `CH06` 流中切免打扰）** | `6`<br>`3`<br>`4` | 汇总 **`100.0% (2/2)`**<br>（规范诊断 QA **`3/3=100%`**） | `411.0 ms`<br>`528.0 ms`<br>**`342.0 / 527.0 ms`** |

### 4.2 319 轮三种子全集、五分钟持续压测与公开流基线（[`artifacts/experiments/qwen35_9b_v22_eval/`](artifacts/experiments/qwen35_9b_v22_eval/)，`Mock=0`）

- **`S1–S12` 3 种子 × 5 方案完整 180 轮配对**：`A-short` 逻辑 Token 较同批 `B0` 节省 **`69.11%`**（`150,834 → 46,594`，其中 `S1+S8` 洪峰省 **`89.59%`**；单变量开启短提醒较 `A-preroute` 净省 **`+14.27%`**，95% 场景簇 Bootstrap CI `[+4.82%, +21.73%]`），最终召回 **`96.53%` (`78/84`)**，按时召回 **`88.19%` (`72/84`)**，汇总召回 **`100.0%` (`21/21`)**，66 轮合并问答 TTFT P50 **`398.0 ms`**。
- **三档 5 分钟持续开环压测（`light / near_saturated / overloaded`，15 轮，41 次关键机会）**：`A-short` 较同批 `B0` 合计节省 **`78.19%`** Token（`188,722 → 41,154`，调用 `743 → 48` 次，其中过载档节省 **`80.29%`**），原评分器与规范诊断双口径均达成 **`41/41 (100.0%)` 按时关键召回、`0` 误打扰、`0` 后台饥饿**，300 秒流结束后排空耗时仅 **`1.87~2.51 s`**。
- **公开半合成 5 分钟原速窗口（`AmI 2018 × GroupAssistBench`，12 轮）**：较同批 `B0` 省 **`68.49%`** Token（P90 窗口省 **`80.66%`**），按协议显式记为 **`UNSCORED (N/A)`**，排空 `0.79~1.97 s`、饥饿 `0` 次。

### 4.3 `1.0` Go 守护进程（`--runtime-engine go`）单卡 RTX 3090 全量扩量真机实测（单提交 `578` 轮，`265` 独立场景/窗口，`6,238` 独立信号，`Qwen/Qwen3.5-9B`，`--max-num-seqs 1`，`Mock=0`）

为彻底消除小样本抽样偏差，在冻结代码提交 `95c8656` 上对 **Go 后端控制面/数据面（`pa-daemon`）** 执行了单卡物理单槽（`1×RTX 3090 24GB`, `TP=1`, `vLLM 0.26.0 --max-num-seqs 1 --enforce-eager`）**`578` 轮全量成对实测**——覆盖**公开打分评测全集 `131` 条独立轨迹（`310` 轮，`4,883` 条独立信号，含全部 `96` 条三模态参数化轨迹、完整三档 5 分钟压测与 `S1–S12` 三种子全集）**以及**本人真实微信 `134` 个未裁剪时间比例窗口（`268` 轮，`1,355` 条真实入站微信，含 `116` 张真实群截图与全部 `3` 条真实群语音）**。原始账本见 [`artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/`](artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/)、[`qwen35_9b_v101_wechat_1v1_60win_numeric/`](artifacts/experiments/qwen35_9b_v101_wechat_1v1_60win_numeric/) 与 [`qwen35_9b_v101_wechat_group_scale_numeric/`](artifacts/experiments/qwen35_9b_v101_wechat_group_scale_numeric/)（早期 `1.0x` 110 轮先导批次完整保留于 [`qwen35_9b_v10_go_dualstack_eval/`](artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/)）：

| 评测批次（`--runtime-engine go`，单卡 `1×3090 TP=1`，`--max-num-seqs 1`，单提交 `95c8656`） | 同批 `B0` Token (`调用` / 问答 TTFT P50) | **`1.0` Go 引擎 `A-v23-m3` Token (`降幅` [95% CI] / `调用`)** | **前台问答 TTFT P50 对比** | 最终召回 / 按时召回 / 对称空格规范召回 | 误打扰 (`B0 → Go A`) / 问答 & 汇总 | Go 网关抢占、预路由与恢复统计 |
|---|---:|---:|---:|---|---|---|
| **全部 `96` 条三模态参数化全集 `parametric_v1`**<br>（`p001..p096`，192 轮，`3,840` 信号，144 机会） | `1,004,766` (`4,032` 次 / `30,009.0 ms`，P95 `52.8s`) | **`184,069` (`-81.68%` [`79.9%..83.4%`] / `513` 次)** | **`30,009.0 → 162.5 ms`**<br>*(提速 **`184.7×`**，P95 `253.8 ms`)* | 原判微平均最终 **`77.08%` (`111/144` vs `B0 2/144`)** / **规范最终 `96.53%` (`139/144`)、按时 `76.39%`** | **`1,216 → 61` (`-95.0%`)** / 真实 Whisper 下汇总 **`56.25%` (`B0 0%`)** | 预路由命中 **`1,320` 次**（零误路由）；真实 Vision OCR + `whisper.cpp` 全量跑通 `96` 轨迹 |
| **三档 5 分钟持续开环压测 `stress_300s`**<br>（`light/near/overloaded`，`1.0x` 原速 6 轮，`705` 信号+`44` 对话，41 机会） | `191,846` (`743` 次 / `6,060.0 ms`，P95 `10.4s`) | **`35,533` (`-81.48%` / `49` 次)**<br>*(三档省 **`75.1% / 79.6% / 83.9%`**)* | **`6,060.0 → 356.0 ms`**<br>*(提速 **`17.0×`**，P95 `424.3 ms`)* | 原判最终 **`97.56%` (`40/41` vs `B0 6/41`)** / **按时 `92.68%` (`38/41` vs `B0 4/41`，宏平均 `93.92%`)** | **`137 → 0`（零误打扰）** / 汇总 **`100%` (`3/3`)** · 饥饿 **`20 → 0`** | 预路由命中 `231` 次；300s 流结束后排空仅 **`4.86~4.97 s`**，过载最大队列深度 `13 → 1` |
| **`S1–S12` 全集三种子完整评测**<br>（`seeds 51/52/53`，72 轮，84 机会） | `157,440` (`621` 次 / `8,127.0 ms`，P95 `16.2s`) | **`66,464` (`-57.78%` [`47.0%..67.0%`] / `190` 次)** | **`8,127.0 → 518.0 ms`**<br>*(提速 **`15.7×`**；`S12` 无关提问 `176~201 ms`)* | 微平均最终 **`92.86%` (`78/84`，宏平均 `91.67%`)** / 单卡 `TP=1` 物理单槽按时 `69.05%` (`58/84`) | **`63 → 6` (`-90.5%`)** / **QA `86.36%` (`B0 64.39%`)** · 汇总 **`100%` (`21/21`)** | `S12` 3 种子关联提问 `893~1,210 ms`（`0` 次 5s 超时）；较双卡 `TP=2`（`72/84` 按时）如实暴露单卡吞吐对 `S5` 五急事的排空折中 |
| **公开脱敏私聊与三模态群聊题库 + 挑战集**<br>（[`WX01–08`](benchmarks/streambench/wechat_burst_v1/) 16 轮 + [`WG01–06`](benchmarks/streambench/wechat_group_v1/) 12 轮 + `CH01–06` 12 轮） | `WX`: `26,035` (`110` 次)<br>`WG`: `12,291` (`54` 次 / `643.0 ms`)<br>`CH`: `6,713` (`30` 次 / `468.0 ms`) | **`WX`: `8,336` (`-67.98%` / `29` 次)**<br>**`WG`: `5,237` (`-57.39%` / `20` 次)**<br>**`CH`: `3,662` (`-45.45%` / `14` 次)** | `WX`: `163.5 → 170.0 ms`<br>**`WG`: `643.0 → 161.5 ms` (`4.0×`)**<br>**`CH`: `468.0 → 180.0 ms` (`2.6×`)** | `WX`: 原判按时宏平均 **`87.50%` (`6/7`)**、**规范 `7/7`**<br>`WG`: 按时 **`4/5 (83.33%)`** 追平 `B0`<br>`CH`: **规范最终与按时均 `5/5 (100%)`** | `WG`: **`6 → 2`**、**QA `5/5 (100%)`**<br>三集汇总均 **`100%`** | **公开集 `310` 轮合计**：`1,399,091 → 303,301` Token（**总省 `78.32%`**，95% CI `[76.06%, 80.22%]`，调用 **`5,590 → 815` `-85.42%`**，误打扰 **`1,435 → 79` `-94.49%`**）；触发 `123` 次 SSE 抢占、`34` 次进槽前 `0`-Token 作废、`55` 次进槽重建、`0` 次半截误发 |
| **本人真实微信私聊 `60` 分层窗口大规模实测**<br>（`P50/75/90/95/98/99 × 10` 共 60 窗 `690` 条入站+`120` 轮对话，`6.0x` 原比例 120 轮；另有 `1.0x` 8 窗省 `82.75%`） | `189,724` (`810` 次 / `3,084.0 ms`，饥饿 `38` 次) | **`38,417` (`-79.75%` [`77.6%..81.6%`] / `133` 次)**<br>*(P90..P99 四档省 **`79.7%~85.5%`**)* | **`3,084.0 → 1,084.0 ms`**<br>*(提速 **`2.85×`**)* | **显式 `UNSCORED (N/A)`**（私人原始会话无人工真值标签，零原文入库） | 排空 P50 `31.1 → 20.3 s` · **后台饥饿 `38 → 0`（清零）** | 门控+预路由非 LLM 消化 **`98.12%`** 碎句/表情包（Stage-B 仅需 `14` 次；[60 窗纯数字账本](artifacts/experiments/qwen35_9b_v101_wechat_1v1_60win_numeric/)） |
| **本人真实 9 微信群 `74` 窗口未裁剪三模态+多人实测**<br>（`43` 多模态窗+`31` 多人讨论窗，`47` 窗 `>=3` 发言人，`665` 条含 **`116` 真图+`3` 真语音**，`raw_unclipped` `6.0x` 148 轮） | `245,577` (`813` 次 / `3,267.0 ms`，饥饿 `97` 次) | **`77,060` (`-68.62%` [`63.5%..73.1%`] / `186` 次)**<br>*(多人讨论窗省 **`76.39%`**、多模态窗省 **`60.81%`**)* | **`3,267.0 → 1,126.0 ms`**<br>*(提速 **`2.90×`**)* | **显式 `UNSCORED (N/A)`**（仓库外 `0o700` 临时目录实跑 Vision OCR + `whisper.cpp` 后即焚） | **后台饥饿 `97 → 9` (`-90.7%`)** · 触发 `10` 次 Go SSE 抢占 | `casual_peer` 省 `74.62%`、`college_notice` 省 `69.17%`、`research_lab` 省 `62.08%`；`116` 张真群图触发 `20` 次 Tier-2 跳过 + `58` 次 Tier-3 2.2× ROI 重检，非 LLM 过滤率 **`87.82%`**（[74 窗纯数字账本](artifacts/experiments/qwen35_9b_v101_wechat_group_scale_numeric/)） |

- **`578` 轮单卡 Go `1.0` 总计与双引擎一致性门禁**：单提交 `95c8656` 跨全部 `265` 个独立公开/真实场景（`578` 轮，`6,238` 独立信号）合计逻辑 Token 从 `1,834,392` 压降至 **`418,778`（总降幅 `77.17%`）**，模型请求从 `7,213` 次降至 **`1,134` 次（总降幅 `84.28%`，`Mock=0`）**；`go-daemon` 全部 5 个 Go 包通过 `go test -race -count=1 ./...`（`0` 竞态告警），全仓 **`443 passed`**；在固定输入离线对照下 `--runtime-engine go` 与 `--runtime-engine python` 的 60 轮真实多模态感知回放召回率、QA 准确率与误打扰 `100%` 逐项一致。

---

## 5. 数据卡、公开源许可证边界与个人采集试点

完整数据构成与防泄漏规范见 **[PA-StreamBench 数据卡](docs/benchmarks/pa-streambench-datacard.md)** 与聚合统计 [public_stats.json](benchmarks/streambench/public_stats.json)：

| 数据分层 | 原始来源与锁定版本 | 许可证 / 公开边界 | 规模与去重核验 | 评测用途 |
|---|---|---|---|---|
| **受控三模态与微信节奏公开题库** | 本项目构建（`S1–S12`、校准集 `C1–C6`、`96` 参数化集、`demo`、`challenge_v1`、私聊题库 [`wechat_burst_v1`](benchmarks/streambench/wechat_burst_v1/) `WX01–WX08`、三模态群聊题库 [`wechat_group_v1`](benchmarks/streambench/wechat_group_v1/) `WG01–WG06`） | **MIT（随仓开源）** | `105` 份独立哈希 PNG 截图、`23` 份独立哈希 WAV 语音，以及基于零文本微信骨架确定性构建的 `8` 道私聊节奏题 + `6` 道三模态群聊考题 | 端到端回归、单变量消融、10 项反例门禁、私聊连发与多发言人群聊三模态评测 |
| **公开真实通知时间轴** | [AmI 2018 Android Notifications](https://github.com/komis1/ami2018-notifications) (`c133240`) | 公开学术仓库（原文不入库） | `14` 名用户、`176,195` 条通知、`19,320` 个非空 300s 窗口（P50=`3` / P90=`17` / P95=`29`） | 真实到达密度建模与五分钟原速窗口时间轴 |
| **公开中文群聊前缀** | [Tencent GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench) | **CC BY-NC 4.0**（原文及衍生流强制输出至仓库外私有目录） | `189` 个群会话，原始字节流级切分严格限制 `turn < min(cut_idx)`，零未来答案泄漏 | 中文半合成五分钟原速流成本、排队与排空评测（`UNSCORED`） |
| **公开多方对话时机** | [PITCH](https://github.com/Social-Futures-Lab/pitch) (`6413b59`) | 公开学术仓库（原文不入库） | 按 `conversation_id` 去重后 **`1,250` 段独立英文会话** | 跨语言公开接入验证与主动介入时间窗对照 |
| **个人真实微信五渠道全景分布与大规模多模态实测** | 本人 `1` 个私聊 + `9` 个研究生真实群聊导出统计（[wechat_pilot.py](src/pa/wechat_pilot.py)、[wechat_group_pilot.py](src/pa/wechat_group_pilot.py)）+ 离线采集台 [tools/diary.html](tools/diary.html) | **严格私有保护**（仓库仅存零中文字符的全景骨架 [wechat_multichannel_stats.json](benchmarks/streambench/wechat_multichannel_stats.json) / [wechat_real_burst_stats.json](benchmarks/streambench/wechat_real_burst_stats.json) 与纯数字账本，原文及原图/原语音绝不入库） | **`65,625` 条真实消息**（私聊 `56,956` 条 `<=10s` `44.94%`；`4` 课题组群 `3,335` 条 `463` 次 `@` + `127` 条附和 + `771` 图；`2` 学院通知群 `3,915` 条 `778` 图；助教群 `105` 条；同学闲聊群 `1,307` 条 `<=10s` `49.11%`；合计 `1,769` 张真图 + `3` 条真语音） | 研究生五渠道真实 IM 噪声分布建模 + **大规模 `134` 窗（私聊 `60` 窗 `690` 条省 `79.75%` + 9 群 `74` 窗 `665` 条含 `116` 真图/`3` 真语音、`47` 窗 `>=3` 人未裁剪时间比例省 `68.62%`）**及 `1.0x` 先导 `15` 窗实测（`UNSCORED`） |

---

## 6. 诚实披露的局限性与失败案例

详见 [docs/experiments/failure-analysis.md](docs/experiments/failure-analysis.md)：
1. **含零冗余反例的 `S1–S12` 混合全集尚未跨过 `80%` Token 降幅线**：尽管在全部 `96` 条三模态参数化全集（**`-81.68%`**）、三档 5 分钟持续压测（**`-81.48%`**，过载档 `-83.94%`）与真实微信私聊 `60` 窗（**`-79.75%`**，`P90..P99` `-79.7%~-85.5%`）均已达到或跨过 `80%` 区间（公开集 `310` 轮总省 **`78.32%`**，`578` 轮总省 **`77.17%`**），但在含零冗余五急事反例 `S5` 与短流密集问答的 `S1–S12` 混合集上降幅目前为 **`57.78%~69.11%`**，且单张 3090（`TP=1 --max-num-seqs 1`）在极端密集急事下的按时召回（`58/84 = 69.05%`）低于双卡 `TP=2`（`72/84 = 88.19%`）。
2. **真实短语音噪声对免打扰汇总的影响**：在 `parametric8` 上 Oracle 理想转写下 `M3` 结构化汇总可达 `4/4 (100%)` 召回，但真实 `whisper.cpp` 对短语音的词尾/同音误识仍使 `96` 条参数化全集真实 ASR 汇总召回停留在 `56.25%`（`B0` 为 `0.0%`）。
3. **混合注意力缓存页对齐与 SSE 流统计限制**：`Qwen3.5-9B` 在 `vLLM 0.26.0` 下采用 `528-token` Mamba 对齐页且 OpenAI SSE 流式响应不逐块回传 `cached_tokens`，短提示词续写主要保障输出连续性而难以触发页级 KV 缓存命中（`>528-token` 长提示词微基准实测命中率为 `20.2%`）。

---

## 7. 安装、双栈测试门禁与真机复现

macOS / Linux 双平台详细说明见 [docs/experiments/reproduction.md](docs/experiments/reproduction.md) 与 [docs/architecture/go-python-dualstack.md](docs/architecture/go-python-dualstack.md)（注：`scripts/mac_vision_ocr.swift` 仅适用于 macOS `Vision.framework`，Linux 自动回退跨平台 OCR 或轨迹固化感知缓存）：

```bash
# 1. 编译 Go 守护进程并运行 Go 并发竞态检测 (-race)
cd go-daemon
go build -o bin/pa-daemon ./cmd/pa-daemon
go vet ./...
go test -race -count=1 ./...
cd ..

# 2. 安装 Python 依赖并运行全量 443 项单元+跨栈回归测试 + 10 项反例门禁（零 GPU 依赖）
uv venv && uv pip install -e ".[dev]"
uv run pytest -v
uv run python scripts/verify_counterexamples.py
uv run python scripts/check_pa_51.py .

# 3. 单独启动常驻 Go 守护进程（可选，CLI 传 --runtime-engine go 时也会按需自动拉起 Unix Socket 守护进程）
uv run pa go-daemon \
  --addr 127.0.0.1:8090 \
  --db-path runs/pa_dualstack.sqlite3 \
  --backend openai \
  --base-url http://127.0.0.1:18029/v1 \
  --backend-profile vllm \
  --model "Qwen/Qwen3.5-9B" \
  --concurrency 1

# 4. 通过 Go 守护进程 (--runtime-engine go) 或 Python 引擎 (--runtime-engine python) 复现 Qwen/Qwen3.5-9B 真机评测
uv run python scripts/run_v23_experiments.py \
  --runtime-engine go \
  --backend openai \
  --base-url http://127.0.0.1:18029/v1 \
  --model "Qwen/Qwen3.5-9B" \
  --batch batch1_s1_s12_seed51 \
  --variants B0 A-v23-m1 A-v23-m2 A-v23-m3 \
  --perception-mode live
```

---

## 8. 开题后研究计划（Roadmap）

1. **单并发双引擎（Go `pa-daemon` vs Python `asyncio`）在双并发 `C=2` 及极限压测下的 P99 尾延迟横向对照**，量化无 GIL Go 协程网关在多槽抢占与高密度 IO 下的抖动收益；
2. **2026-12-26 – 2027-01-09 个人 14 天真实多模态试点**（`tools/diary.html`，01-02 冻结代码与评分器，01-03 至 01-09 独立留出盲测）；
3. **自适应汇总预算与截止期裕度（Deadline Slack）有界让位**，在不损失 `28/28` 按时召回的前提下向混合全集 `80%` 逻辑 Token 降幅推进，并推进跨天记忆与端侧 `llama.cpp / PolyStrata` 实测。

---

## 9. 参考项目、论文与许可证

- 参考开源项目：[simplexai-labs/linger](https://github.com/simplexai-labs/linger) · [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) · [volcengine/OpenViking](https://github.com/volcengine/OpenViking)
- 公开数据源：[AmI 2018 Notifications](https://github.com/komis1/ami2018-notifications) · [Tencent GroupAssistBench (CC BY-NC 4.0)](https://huggingface.co/datasets/tencent/GroupAssistBench) · [PITCH](https://github.com/Social-Futures-Lab/pitch)
- 风险校准参考论文：Angelopoulos et al., *Conformal Risk Control*, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) (ICLR 2024)
- 许可证：本仓库 Go 与 Python 源码及自建合成评测集采用 [MIT License](LICENSE) 开源（第三方公开数据集严格遵循各自原始许可证且原始语料不随本仓库分发）。
