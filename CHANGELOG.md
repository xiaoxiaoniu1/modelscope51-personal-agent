# 版本演进与每次修改指标变化总账（`CHANGELOG.md`）

为了避免多轮代码迭代与真机实验后记混“每一版到底改了什么、指标为什么变高或变低”，本文件集中记录仓库每一次上云推送的**代码改动清单**、**实验配置变化**以及**修改前后的核心指标对比**。

> **维护约定（已写入 [AGENTS.md](AGENTS.md)）**：今后每次向 GitHub 提交架构修改或新实验结果时，**必须**在本文件顶部新增一节，写明：① 改了什么代码；② 在什么硬件/模型/数据集上跑的；③ 核心指标相对上一版怎么变的；并在里程碑节点同步发布 [GitHub Release](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases)。

---

## 一、一分钟看懂：历次版本演进与核心指标总览表

> **版本命名与口径说明**：自 2026-12-26 起，仓库正式定名为 **`1.0`（`v1.0.0`：Go + Python 双栈正式版，软件包版本从 `0.1.0` 升级至 `1.0.0`）**；此前 `0.1.0` 纯 Python 研发期的迭代快照标签（`v1.0-prototype`、`v2.0-frozen`、`v2.1-preview`、`v2.2-release`）完整保留在 Git 历史与 Releases 中供溯源核查。自 `v2.0-frozen` 起所有真机实验均使用 **`Qwen/Qwen3.5-9B` + 单并发 `concurrency=1` + 严格极性/多字段评分器**，不同硬件与提交批次严格分列，绝不跨批次混用 `B0` 或混入离线 `Mock` 数据。

| 版本标签 (Commit) | 日期 | 这一版用大白话讲改了什么 | 模型 / 硬件与并发 / 实验规模 | `S1–S12` 混合集逻辑 Token 降幅 (洪峰 `S1+S8`) | 最终关键召回 / 按时关键召回 (`S1–S12`) | 问答准确率 / 合并首字延迟 P50 | 配对补测 / 挑战集 / 五分钟压测表现 | 压测排空耗时 / 饥饿 / 双栈一致性 | 自动化测试通过数 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **[`v1.0.0`](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v1.0.0)** (**1.0 双栈正式版**，含 Go 单卡 110 轮真机、五渠道 `65,625` 条微信全景/真图真语音私测与公开题库 `WX01–WX08` / `WG01–WG06`) | 2026-12-26 | **升级为 `Go + Python` 双栈架构（6,000+ 行 `go-daemon/`）+ `M1/M2/M3` 升级 + 接入本人五渠道 `65,625` 条真实微信（私聊+课题组/学院/助教/同学 9 群 `1,769` 图 `3` 语音）零文本全景统计、真图/真语音原速私测，以及公开题库 `wechat_burst_v1` 与三模态群聊题库 `wechat_group_v1`（并修复多发言人前缀与多行 OCR 卡片归约切分）** | `Qwen3.5-9B` · **110 轮 Go 引擎单卡 `TP=1 --max-num-seqs 1` 真机实验（80 轮公开打分集 + 30 轮真实微信私聊/多模态群聊流）+ 128 轮 Python 引擎成对实验 (`Mock=0`)** | Go 单卡 `58.22%` / Python 同批 `63.06%` | Python 批 **`28/28 (100%)` 按时**；Go 单卡 `TP=1` 最终 **`95.83%` (`27/28`)** | QA **`86.36%`**（双引擎一致）；Go 单卡 TTFT P50 **`11,415→776.5 ms` (`14.7×`)** | **私聊真流省 `82.75%`、群聊 23 真图+1 真语音 7 窗省 `57.65%`（课题组群省 `82.08%`）**；**公开私聊题 `WX01–WX08` 省 `68.00%`（规范召回/QA `100%`）**；**公开三模态群聊题 `WG01–WG06` 省 `55.88%`（按时 `4/5` 追平 `B0`，QA `5/5=100%`，TTFT `4.8×`）**；Go `parametric8` 省 **`85.67%`** | Go 实测触发 `22+` 次 SSE 毫秒抢占 + `vLLM` 前缀续写 + 进槽前 `0` Token 作废 | **`442 pytest` + `5 Go -race` 包** |
| **[`v2.2-release`](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v2.2-release)** (实验码 `3d22096`, `--policy-prerouting --urgent-short-path`) | 2026-12-25 | **修复 `0/12` 地点与短语音缺陷 + 建设 `PA-StreamBench` 三源公开流初版 + 新增单开关“紧急短提醒通道（`A-short`）” + 最小只读记忆接口**：在不改金标与原评分器下增加对称空格规范诊断列与显式 `UNSCORED` 路径 | `Qwen3.5-9B` · `2×3090 TP=2` 应用锁 `c=1` · **319 轮同批真机实验 (`Mock=0`)** | **`69.11%`** (`89.59%`)；较同批 `A-preroute` 再省 **`+14.27%`**（95% CI `[+4.8%, +21.7%]`） | **`96.53%` (`78/84`)** / **`88.19%` (`72/84=85.71%`)**（迟到从 `42` 压至 `6` 项；`S7` 汇总 `100%`） | **`89.39%`** (`A-fix 92.42%`) / **`398.0 ms`**（8 条补测规范 QA **`8/8`**） | **`+72.62% / +76.61% / +80.29%`**（合计省 **`78.19%`**；公开 5min 原速窗省 **`68.49%`**） | **`1.87~2.51s`** / **`0` 次** / **`41/41 (100.0%)` 零误打扰** | **`282 passed`** |
| **`v2.2 (A-preroute 对照组)`** (`3d22096`, `short=False`) | 2026-12-25 | **仅含 `v2.2` 质量修复 + 策略预路由（不开短提醒通道）**：修好 `"请到..."` / `<设施><数字>号` 地点提取、短语音 `<6s` 低置信有界重验、单行紧凑汇总与日程上下位主题匹配 | `Qwen3.5-9B` · 与上组同批 `c=1` 配对 | `63.97%` (`89.53%`) | `96.53%` (`78/84`) / `86.11%` (`70/84=83.33%`) | `89.39%` / `466.5 ms` | `+67.14% / +73.25% / +78.06%`（合计省 `75.20%`） | `1.85~2.59s` / `0` 次 / 原判 `6/41`（空格规范 `41/41`） | **`282 passed`** |
| **[`v2.1-preview`](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v2.1-preview)** (`cbe77b3` / 实验码 `2955fa8`, `--policy-prerouting`) | 2026-12-25 | **在 `A-fix` 基础上开启“策略预路由（`PolicyPreRouter`）”**：免打扰期确认无告警、无冲突、无反转的普通消息本地直接归入汇总，跳过 9B 模型 JSON 提取（改规则自动补验） | `Qwen3.5-9B` · 单卡 3090 `c=1` · **98 轮真机配对实验** | **`62.16%`** (`89.66%`)；较 `A-fix` 配对净省 **`+5.22%`**（`S2` 省 `37.2%`） | **`95.37%`** / `60.65%`（`S2` 按时召回 `0% → 100%`） | **`86.36%`** (`+3.03 pp`) / **`747.5 ms`** | **`+66.9% / +71.9% / +78.1%`**（较 `A-fix` 再省 `69%~74%`） | **`5,634 ms`** / **`0 / 0 / 0` 次（彻底清零）** | **`195 passed`** |
| **`v2.1 (A-fix 对照组)`** (`2955fa8`, `pre=False`) | 2026-12-25 | **仅修 4 项工程缺陷（不开预路由）**：删掉偷看离线 `related_matters` 标签；不再让前台问答傻等后台通知润色 5 秒；收紧 Stage-B `1024→420` 上限并保留抢占排队时间戳防饥饿；恢复控制器优先查硬过期 | `Qwen3.5-9B` · 单卡 3090 `c=1` · 与上组同批 98 轮配对 | `60.07%` (`89.66%`) | `96.76%` / `62.04%`（暴露单槽极速抢占挤占急事截止线的新矛盾） | `83.33%` / **`241.0 ms`**（较 `v2.0` 缩短 `93.7%`） | `-29.6% / +8.4% / +28.5%` | **`5,847 ms`**（从 `113.9s` 修好！）/ `2 / 11 / 27` 次 | **`195 passed`** |
| **[`v2.0-frozen`](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v2.0-frozen)** (`aaf6132` / 实验码 `3f160f0`) | 2026-12-24 | **第一轮审计后全面重构 + 换用 `Qwen3.5-9B`**：彻底清除提示词/文件名答案泄漏；重写严格极性评分器；补齐 `B0/B1/B2/B3/C0/A` 对称问答上下文与汇总义务；`run_id` 隔离数据库；实现五动作恢复与按事项时间水位线；扩建至 120 条轨迹 | `Qwen3.5-9B` · 单卡 3090 `c=1 & c=2` · **940 轮真机实验** | **`61.25%`** (`90.59%`；`c=2` 为 `65.16%`) | **`97.22%`** / **`77.64%`**（`c=2` 为 `98.61% / 89.31%`） | **`90.91%`** / `3,841.5 ms`（轨迹 P50 均值 `3,505.6 ms`） | `-7.5% / +14.9% / +35.3%` | `113,887 ms`（活锁异常）/ `26 / 24 / 38` 次 | `158 passed` |
| **[`v1.0-prototype`](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/releases/tag/v1.0-prototype)** (`1132ea8`，*历史归档*) | 2026-12-23 | **初版开源原型跑通三模态全链路**：生成真实 PNG 截图 + WAV 语音，接通 Apple Vision OCR + `whisper.cpp`，实现初版门控、SSE 断连续生与 Guided-JSON 提取 | `Qwen3-4B` · 单卡 3090 `c=1` · 仅 `S1–S6` 单轮 | *旧口径 `S1–S6` 省 `74.6%`*（存在提示词含测试实体、基线问答缺上下文、宽松 `must_contain_any` 评分等问题，已归档作废） | *旧宽松评分 `100%`*（反例查出答反极性也能得分） | *旧口径* / `S6` 全局锁阻塞达 `5,740 ms` | 未建压测集 | 未建压测集 | `28 passed` |

---

## 二、逐版本详细修改记录与前后指标变化

### 00. [`v1.0.0`] — Go + Python 双栈架构 `1.0` 正式版（Go 抢占网关/WAL 事务守护进程 + `M1` 时点记忆排序 + `M2` 进槽前新鲜度栅栏 + `M3` 结构化汇总）（2026-12-26）

- **Git 标签 / 软件包版本**：`v1.0.0`（`pyproject.toml` 与 `pa.__version__` 正式定版为 `1.0.0`；128 轮 `Qwen/Qwen3.5-9B` 真机成对实验锁定单提交 `0ab891f`）
- **本轮为什么要改（大白话）**：
  1. **架构层升级为 Go + Python 双栈**：此前全部有状态控制面（单槽优先级排队、SSE 流式断连抢占、五动作恢复、SQLite WAL 事务与 Outbox 复验）和 AI 感知/语义层挤在同一个 Python 进程里。对齐出题方 Simplex AI `Linger` 的 Go 守护进程工程边界与个人 `Go 后端 + Python AI Agent` 技术栈，本版将高并发控制面与事务数据面完整构建为独立的 **Go 守护进程（`go-daemon/`，6,000+ 行 Go）**，通过 Unix Domain Socket / Loopback HTTP 与 Python 感知/Agent 编排层协同。
  2. **算法与状态一致性补齐三处短板（`M1 + M2 + M3`）**：
     - **`M1`（查询感知时点记忆排序与 `S9/S11` 关键召回修复）**：修复多事项场景下问答上下文仅按时间截断挤出被问事项，以及 `S9/S11` 跨源演化的迟到/漏报问题；
     - **`M2`（Linger 式进槽前新鲜度栅栏 `enable_slot_entry_freshness`）**：解决 `CH06` 流中切换免打扰时，早已排队在网关门口的旧通知仍然消耗模型槽位并误发的问题；
     - **`M3`（确定性结构化事实头 + LLM 尾动态汇总 `enable_structured_digest`）**：解决长免打扰汇总里大模型自由发挥漏掉关键结构化事实或把“成功”反写成“失败”的问题。

#### 00.1 具体修改了哪些代码与新增资产
- **Go 后端高并发控制面与事务数据面（`go-daemon/`）**：
  - [go-daemon/internal/store/](go-daemon/internal/store/)：8 张 SQLite WAL 表全量按 `run_id` 隔离；`writeMu` 串行写事务防锁冲突；`CommitMatterAndOutbox` 同事务原子落盘与撤销旧草稿；`VerifyAndDeliver` 投递前 CAS 核验；`QueryMemoryAsOf` 时间点一致性快照索引查询。
  - [go-daemon/internal/gateway/](go-daemon/internal/gateway/)：`container/heap` 最小堆调度（前台优先 + `/gateway/boost` 关联问答优先级继承租约 + `max_bg_wait_ms` Aging 防饥饿 + 最短松弛时间 LST）；`context.WithCancel` 全阶段中断 OpenAI/`vLLM` SSE 流并支持 `continue_final_message` 前缀续生；原生实现进槽前新鲜度检查、五动作恢复控制器与 `ev#001 / ref#001` 提示词脱敏。
  - [go-daemon/internal/server/](go-daemon/internal/server/) & [go-daemon/cmd/pa-daemon/main.go](go-daemon/cmd/pa-daemon/main.go)：支持 Unix Socket / TCP 双模式监听、`PA_DAEMON_READY` 无缓冲握手及 NDJSON 双向交互式槽位校验协议。
- **Python AI 感知/语义优化与跨栈桥接（`src/pa/`）**：
  - [src/pa/go_bridge.py](src/pa/go_bridge.py) & [src/pa/cli.py](src/pa/cli.py)：封装 `GoDaemonProcess`、`GoSQLiteStoreProxy` 与 `GoPriorityGatewayProxy`，全命令支持 `--runtime-engine {python,go}` 与 `uv run pa go-daemon`；新增 16 项真实 Unix Socket / TCP 跨进程回归测试 [tests/test_v30_go_python_dualstack.py](tests/test_v30_go_python_dualstack.py) 与架构文档 [docs/architecture/go-python-dualstack.md](docs/architecture/go-python-dualstack.md)。
  - [src/pa/memory.py](src/pa/memory.py)、[src/pa/model.py](src/pa/model.py)、[src/pa/scheduler.py](src/pa/scheduler.py)、[src/pa/semantic.py](src/pa/semantic.py)、[src/pa/reducer.py](src/pa/reducer.py)：完成 `M1` 查询感知时点记忆排序、`M2` 进槽前 `0` Token 作废/改路由栅栏、`M3` 结构化头+尾汇总及 `incident:*` 多轮低置信语音增量保护。

#### 00.2 核心指标变化对照（单卡 RTX 3090 + `Qwen/Qwen3.5-9B` + `vLLM 0.26.0` 单槽 `c=1`，`Mock=0` 共 128 轮 + 双栈 60 轮对齐）

| 评测批次 / 验证维度 | 同批 `B0` 直推 | `A-v23-m1` | `A-v23-m2` (+进槽栅栏) | **`1.0` (`A-v23-m3`)** | 核心变化与工程收益 |
|---|---:|---:|---:|---:|---|
| **`S1–S12` (`seed=51`, 48 轮)** 逻辑 Token (较同批 `B0` 降幅) | `52,423` (`0%`) | `20,596` (`60.71%`) | `19,000` (`63.76%`) | **`19,366` (`63.06%`)** | 模型调用从 `207` 次压至 **`60` 次**（省 `71.0%` 调用） |
| **`S1–S12` (`seed=51`)** 最终召回 / 按时召回 (`28` 机会) | `25/28` / `25/28` (`83.33%`) | **`28/28` / `28/28` (`100%`)** | **`28/28` / `28/28` (`100%`)** | **`28/28 (100%)` / `28/28 (100%)`** | **`0` 迟到、`0` 漏报**；误打扰从 `22` 次压至 **`1` 次**，汇总召回 **`7/7 (100%)`** |
| **`parametric8` 真实 ASR** (`32` 轮) 逻辑 Token / 规范召回 / 汇总 | `83,047` / `8/12` / `0%` | `19,696` (`-76.28%`) / `10/12` / `0%` | `20,560` (`-75.24%`) / **`12/12`** / `0%` | **`14,941` (`-82.01%`) / `12/12` / `50.0%`** | Token 降幅跨过 **`82.01%`**，TTFT P50 `16,355.5 → 235.0 ms`；**Oracle ASR 诊断下 `M3` 汇总达 `4/4 (100%)`** |
| **`challenge_v1` (`CH01–CH06`, 24 轮)** 规范召回 / 汇总召回 | `4/5 (80%)` / `100%` | `4/5 (80%)` / `100%` | **`5/5 (100%)` / `100%`** | **`5/5 (100%)` / `100%`** | **`M2` 进槽前新鲜度栅栏在槽位入口直接改路由，彻底攻克 `CH06` 流中切免打扰反例** |
| **Go 引擎单卡物理单槽真机实测（52 轮，`--runtime-engine go`，`1×3090 TP=1 --max-num-seqs 1`，`Mock=0`）** | `S1–S12`: `52,682` (`11,415 ms`)<br>`param8`: `83,072` (`23,008 ms`) | — | — | **`S1–S12`: `22,012` (`-58.22%`, `776.5 ms` `14.7×`)**<br>**`param8`: `11,901` (`-85.67%`, `169.0 ms` `136×`)** | `S1–S12` 最终 **`27/28 (96.43%)`**、QA **`86.36%`**、汇总 **`7/7`**；`param8` 原判最终 **`11/12`（规范 `12/12`）**、误打扰 `52→1`、真实 Whisper 汇总升至 **`75.0%`**；Go 网关在真实 `vLLM` 上完成 `20` 次 SSE 抢占、`9` 次前缀续写（`resumed_ok`）与 `6` 次进槽前 `0` Token 作废 |
| **公开脱敏微信节奏题库 `wechat_burst_v1`（16 轮，`WX01–WX08` 冻结题，`--runtime-engine go`，`Mock=0`）** | `26,042` (`110` 次，原判按时 `5/7 = 71.4%`，汇总 `50%`) | — | — | **`8,333` (`-68.00%` 降幅，`29` 次，原判按时 `6/7 = 85.7%` / 宏平均 `87.5%`，规范召回 `7/7 = 100%`，规范 QA `7/7 = 100%`，汇总 `2/2 = 100%`)** | 直接基于零文本真实微信连发骨架 `wechat_real_burst_stats.json` 确定性构建（`scripts/build_wechat_burst_v1.py --verify`），并驱动修复了口语无介词时间地点连写（`"19:15学苑餐厅"`）与句末聚焦触发（`"只有...马上提醒我"`）两处通用中文语法解析盲区 |
| **公开脱敏三模态群聊题库 `wechat_group_v1`（12 轮，`WG01–WG06` 冻结三模态题，`--runtime-engine go`，真实 Vision OCR + `whisper.cpp`，`Mock=0`）** | `12,340` (`54` 次，按时 `4/5` / 宏平均 `83.33%`，误打扰 `6`，TTFT P50 `2,487.5 ms`) | — | — | **`5,444` (`-55.88%` 降幅，`21` 次，按时 `4/5` / 宏平均 `83.33%` 追平 `B0`，QA `5/5 = 100%`，汇总 `1/1 = 100%`，误打扰 `6 → 2`，TTFT P50 `514.0 ms` `4.8×`)** | 基于五渠道群聊骨架 `wechat_multichannel_stats.json` 确定性构建真 `.png` 海报/卡片 + 真 `.wav` 普通话语音（`scripts/build_wechat_group_v1.py --verify`）；驱动修复多发言人前缀（`S1 · `）与多行 OCR 卡片切分导致同一评审拆成多事项的通用缺陷（`WG04` 唯一提醒失分系真实 `whisper.cpp` 将 `"报告厅"` 识别为 `"报告听"`，`B0` 同样失分，绝不硬编码同音词篡改） |
| **本人真实微信私聊分层窗口 `1.0x` 原速真机实测（16 轮，`--runtime-engine go`，8 窗 92 条入站，`UNSCORED`，`Mock=0`）** | `25,237` (`108` 次，洪峰插问 TTFT P50 `450 ms`、峰值 `3,031 ms`) | — | — | **`4,353` (`-82.75%` 降幅，`16` 次，TTFT P50 `218 ms`、P99 峰值 `188 ms` `16.1×`)** | 按哈希确定性抽取 `P50=4 / P90=11 / P95=13 / P99=18` 各 2 窗：四档分别省 **`71.08% / 82.00% / 83.62% / 85.92%`** Token；门控与预路由零模型成本消化 `91/92 (98.91%)` 碎句/表情包，排空 P50 `3.59s`、饥饿 `0`；入库产物通过全文件“零中文字符、零账号 ID”审计 |
| **本人真实微信群多模态窗口 `1.0x` 原速真机实测（14 轮，`--runtime-engine go`，4 类群 7 窗 46 条含 `23` 真群图 + `1` 真语音，`UNSCORED`，`Mock=0`）** | `16,964` (`60` 次，插问 TTFT P50 `338 ms`、峰值 `1,717 ms`，排空 P50 `4.62s`) | — | — | **`7,185` (`-57.65%` 降幅，`18` 次，其中 `research_lab` 课题组群省 `82.08%`；TTFT P50 `183 ms`、峰值 `495 ms` `3.5×`，排空 P50 `2.61s`、饥饿 `0`)** | 在仓库外 `0o700` 临时目录对真实群截图/语音实跑 Apple Vision OCR（触发 `9` 次 Tier-2 帧差跳过 + `9` 次 Tier-3 2.2× ROI 重检）与 `whisper.cpp` 后即焚；非 LLM 过滤率 `82.61%`，触发 `2` 次真实 Go SSE 抢占，入库账本 100% 零中文字符 |
| **Go vs Python 双栈引擎一致性 + 自动化测试规模** | — | — | — | **`442 pytest` + `5` 个 Go `-race` 包全绿** | 真实 Vision OCR + `whisper.cpp` 下 `60` 轮双引擎召回/QA/误打扰 **`100%` 逐项一致**，`0` 数据竞态 |

- **原始日志与报名提案位置**：五渠道 `65,625` 条微信零文本全景统计 [benchmarks/streambench/wechat_multichannel_stats.json](benchmarks/streambench/wechat_multichannel_stats.json) & 群聊三模态纯数字真机账本 [artifacts/experiments/qwen35_9b_v10_wechat_group_multimodal_numeric/](artifacts/experiments/qwen35_9b_v10_wechat_group_multimodal_numeric/) · 私聊纯数字真机账本 [artifacts/experiments/qwen35_9b_v10_wechat_pilot_numeric/](artifacts/experiments/qwen35_9b_v10_wechat_pilot_numeric/) & 零文本连发统计 [benchmarks/streambench/wechat_real_burst_stats.json](benchmarks/streambench/wechat_real_burst_stats.json) · Go 引擎单卡公开集真机账本 [artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/](artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/) · Python 引擎成对账本 [artifacts/experiments/qwen35_9b_v23_m2_m3_eval/](artifacts/experiments/qwen35_9b_v23_m2_m3_eval/) · 双栈架构说明：[docs/architecture/go-python-dualstack.md](docs/architecture/go-python-dualstack.md) · **`1.0` 报名表提案与一页技术方案 PDF**：[docs/proposal/registration-proposal.md](docs/proposal/registration-proposal.md) / [docs/proposal/proposal.md](docs/proposal/proposal.md) / [docs/proposal/ModelScope_5.1_一页技术方案.pdf](docs/proposal/ModelScope_5.1_一页技术方案.pdf)

---

### 0. [`v2.2-release`] — `PA-StreamBench` 初版、质量缺陷修复、紧急短提醒通道与只读记忆接口 319 轮真机配对版（2026-12-25）

- **Git 标签 / Commit**：`v2.2-release`（全部 319 轮真机实验锁定冻结源码提交 `3d22096b9fc5b48c8c9d92b46aa3408468258c31`）
- **本轮为什么要改**：
  1. 独立审计 `v2.1`（`757580e` / 实验码 `2955fa8`）98 轮原始日志发现：① 8 条正负配对低冗余补测（`p001..p059`）因 `"请到..."`/`<设施><数字>号` 地点未提取、`_notify_prompt` 未传当前 `location`、短语音 `"资料核验失败"` 被 `whisper.cpp` 过宽音频窗稀释误识以及 `Qwen3.5-9B` 数字两侧空格排版差异，导致提醒 `0/12`、问答 `0/8`；② `S1–S12` 共 84 次关键提醒机会中仍有 `42` 次迟到（按时微平均仅 `32/84 = 38.10%`），`S7` 汇总被 Markdown 标题挤占截断（`75%`），`S10` 超时提示词含 `"此前"` 误触发评分器历史值否定分支；
  2. 评测集此前以自建受控轨迹为主，缺少真实公开通知时间轴与真实群聊语料的接入边界，且无提醒真值时旧评分器默认返回 `1.0` 易造成虚高误解。

#### 0.1 具体修改了哪些代码与新增资产（Codex 双 Worktree 并行开发 + AGY 独立验收）
- **任务 A：`PA-StreamBench v0.1` 公开源适配器与评测口径硬化**：
  - [src/pa/evaluator.py](src/pa/evaluator.py)：新增 `load_gold_optional` 与显式 `UNSCORED`（无目标时返回 `None / N/A`，绝不返回 `1.0`）；在**不修改原评分器与任何 `gold.json`** 的前提下新增对称独立诊断函数 `evaluate_run_spacing_diagnostic`。
  - [src/pa/streambench.py](src/pa/streambench.py) & `scripts/streambench_{audit,prepare,replay}.py`：接入 `AmI 2018`（`176,195` 条通知、`19,320` 个非空 300s 窗口，P50/P90/P95 = `3/17/29`）、腾讯 `GroupAssistBench`（原始字节流级切分，严格仅解码 `turn < min(cut_idx)` 前缀，零未来发言泄漏）与 `PITCH`（`1,250` 独立英文会话）；`_private_output` 强制拒绝把含第三方文本的生成流写入任何 `.git` 仓库目录。
  - 新增数据卡 [docs/benchmarks/pa-streambench-datacard.md](docs/benchmarks/pa-streambench-datacard.md)、离线单页个人采集工作台 [tools/diary.html](tools/diary.html) 以及先冻结标签后跑分的 6 探针挑战集 `benchmarks/streambench/challenge_v1/`（`CH1–CH6`）。
- **任务 B：运行时质量修复、唯一新增调度变量 `--urgent-short-path` 与最小只读记忆边界**：
  - [src/pa/perception.py](src/pa/perception.py)、[src/pa/reducer.py](src/pa/reducer.py)、[src/pa/policy.py](src/pa/policy.py)：支持 `<6s` 且词元最低置信度 `<0.30` 的短语音按比例 `--audio-ctx` 有界二次识别（零硬编码同音词替换）；补齐通用中文地点提取与 `complete_summary` 结构化字段保护；支持多提示词日程标题前缀匹配与上下位日程主题扩展（`面试→一面/二面`、`会议→组会`）。
  - [src/pa/scheduler.py](src/pa/scheduler.py) & [src/pa/cli.py](src/pa/cli.py)：借鉴 `OpenViking / SuperAgent` 先归档后唤醒与发送前时效栅栏设计；修复 `_notify_prompt` 地点注入与单行紧凑汇总；新增**唯一调度变量 `enable_urgent_short_path`（默认 `False`，CLI `--urgent-short-path`）**——仅依据在线用户规则、已到达高置信完整事实与实时单槽忙碌状态，经同事务 Outbox 复核先行交付确定性短提醒（与旧 `[降级模板]` 失败兜底严格分列统计，严禁读取 `gold` 或 `delivery_deadline_ms`）。
  - [src/pa/memory.py](src/pa/memory.py) & [docs/architecture/personal-agent-memory-design.md](docs/architecture/personal-agent-memory-design.md)：实现按 `(owner, scope, as_of_ms, token_budget)` 隔离查询历史有效快照与未过期规则的 `ReadOnlyMemoryView`（新消息不覆盖历史时点真值）。
  - 新增 60–90 秒可复现三模态回放演示 [scripts/demo_v22_replay.py](scripts/demo_v22_replay.py) + `benchmarks/demo_interview_focus/`，新增可配置 9B 单卡启动脚本 [scripts/slurm_vllm_qwen35_9b_single_slot.sh](scripts/slurm_vllm_qwen35_9b_single_slot.sh)（保留旧脚本不动），测试从 `195` 项扩充至 **`282 passed`**。

#### 0.2 核心指标变化对照（`Qwen/Qwen3.5-9B` + `vLLM 0.26.0` · 同批 `C=1` 配对 · `Mock=0` 共 319 轮）

| 评测子集与核心指标 | 同批 `B0` 直推 | 同批 `A-fix` | 同批 `A-preroute` | **`v2.2` `A-short` (`pre+short`)** | 相对旧版与同批基线的真实变化 |
|---|---:|---:|---:|---:|---|
| **`S1–S12`（180 轮）** 全集逻辑 Token (较同批 `B0` 降幅) | `150,834` (`0%`) | `54,683` (`63.75%`) | `54,347` (`63.97%`) | **`46,594` (`69.11%`)** | 较同批 `A-preroute` 净省 **`14.27%`**（95% 场景簇 CI `[+4.82%, +21.73%]`）；`S1+S8` 洪峰省 **`89.59%`** |
| **`S1–S12`** 最终召回：宏平均 (`36`) / 微平均 (`84`) | `83.33%` (`75/84`) | `96.53%` (`78/84`) | `96.53%` (`78/84`) | **`96.53%` (`78/84=92.86%`)** | `S11` 从 `v2.1` `66.67%` 升至 **`83.33%`**；汇总召回全部 **`21/21 (100%)`**（`S7` 截断清零） |
| **`S1–S12`** 按时召回：宏平均 (`36`) / 微平均 (`84`) | `73.61%` (`70/84`) | `82.36%` (`65/84`) | `86.11%` (`70/84`) | **`88.19%` (`72/84=85.71%`)** | 迟到事项从 `v2.1` 的 `42` 项 → `A-preroute` `8` 项 → **`A-short` `6` 项**；`S5` 达 `15/15` 按时且省 `32.31%` |
| **`S1–S12`** 问答准确率 (`n=33`) / 66 轮合并 TTFT P50 | `78.79%` / `3,910.0 ms` | **`92.42%`** / `419.0 ms` | `89.39%` / `466.5 ms` | **`89.39%`** / **`398.0 ms`** | `S10` 问答从 `0%` 升至 **`100%`**；`S12` 无关提问均值 **`100.7 ms`** (`0 ms` 等待) |
| **8 条配对补测 `p001..p059`**（真实 ASR，40 轮） | `82,364` (`0%`) | `24,270` (`70.53%`) | `15,214` (`81.53%`) | **`14,441` (`82.47%`)** | 原评分器提醒 `0/12 → 7/12`（全按时）；**空格规范诊断列提醒 `12/12`、按时 `12/12`、问答 `8/8 (100%)`**，追平 Oracle ASR 上限 |
| **公开半合成 5min 原速窗**（`AmI×GroupAssist`，12 轮） | `14,702` (`52` 次) | `5,800` (`8` 次) | **`4,632` (`6` 次，省 `68.49%`)** | —（四组协议对照） | P90 (`17` 条) 省 **`80.66%`**；显式 `UNSCORED (N/A)`，满 300s 后排空 `0.79~1.97s`、饥饿 `0` |
| **三档 5 分钟持续压测**（`1.0x` 原速，15 轮，41 机会） | `188,722` (`743` 次) | `203,218` (`246` 次) | `46,796` (`83` 次，省 `75.20%`) | **`41,154` (`48` 次，省 `78.19%`)** | `overloaded` 省 **`80.29%`**；**原判与规范双口径均达 `41/41 (100%)` 按时召回、`0` 误打扰、`0` 饥饿** |
| **冻结挑战集 `challenge_v1`**（`CH1–CH6`，30 轮） | `6,437` (`7` 误打扰) | `2,243` (`3` 误打扰) | **`2,246` (省 `65.11%`)** | `2,528` (省 `60.73%`) | 空格规范召回 `4/5 (80%)`、QA `3/3 (100%)`、汇总 `2/2 (100%)`（如实保留 `CH6` 流中免打扰边界失分） |

- **尚存不足与原始日志**：含零冗余反例的 `S1–S12` 混合集逻辑 Token 降幅目前为 `69.11%`（距 `80%` 目标差 `10.89` 个百分点）；`S10` 中途撤销时 `A-short` 提前提醒会每轮多产生 `1` 次需事后更正的打扰（36 轮误打扰 `9 → 12`）。全部原始账本见 [artifacts/experiments/qwen35_9b_v22_eval/](artifacts/experiments/qwen35_9b_v22_eval/)，详尽报告见 [docs/experiments/v22-upgrade-report.md](docs/experiments/v22-upgrade-report.md)。

---

### 1. [`v2.1-preview`] — 报名前正确性修复 + 策略预路由（`PolicyPreRouter`）真机配对版（2026-12-25）

- **Git 标签 / Commit**：`v2.1-preview`（文档与发布提交 `cbe77b3`，真机实验锁定运行时源码提交 `2955fa8`）
- **本轮为什么要改**：
  1. 第二轮交叉复核发现 `v2.0` 存在 4 处真实工程缺陷：`scheduler.py` 读取了测试集手工标注的 `turn.related_matters`；前台提问误等后台通知文案润色任务导致白等 `5.0~5.2 秒`；五分钟 `light` 压测因单次 Stage-B 撞上 `1024 tokens` 上限且抢占后重置排队时间而拖出 `113.9 秒` 排空异常；`VersionAwareRecoveryController` 在有 `recovery_validator` 时跳过了硬过期检查。
  2. 同时在 `v2.0` 压测中，就算用户开启了免打扰（“其他群消息晚点汇总”），大量带日期/书名号的普通海报与通知仍然先进入 Stage-B 调一次 `Qwen3.5-9B` 提取 JSON（每次吃掉 `500~1,100` Token 并占死唯一槽位），提取完才被分进汇总，造成 `24~38` 次后台饥饿。

#### 1.1 具体修改了哪些代码与文档
- **运行时正确性修复（构成 `A-fix` 对照组）**：
  - [src/pa/scheduler.py](src/pa/scheduler.py)：彻底删除对 `turn.related_matters` 与 `turn.query_kind` 的读取，仅凭用户自然语言 `turn.text` 在线推断事项依赖与策略指令；不再把状态已落盘的通知润色任务 `_settle_and_dispatch_matter` 注册进 `_in_flight_batches`；超时后注入 `_TIMEOUT_WARNING` 防止拿旧快照冒充最新事实。
  - [src/pa/model.py](src/pa/model.py)：新增 `hard_expires_at_ms` 并在 `VersionAwareRecoveryController.decide()` 最前检查；`PriorityModelGateway` 新增 `inherit_priority()` 优先级继承并在抢占重入队时保留首次 `enqueued_ms` 防饥饿。
  - [src/pa/semantic.py](src/pa/semantic.py) & [src/pa/reducer.py](src/pa/reducer.py)：Stage-B `max_tokens` 从 `1024` 收紧为 `min(420, 140 + 95 * len(batch))` 并为 Schema 增加长度上界；修复 `_GATE_RE` 截断中文量词后缀（保留 `25号站台`）。
- **唯一新增功能机制（构成 `A-preroute` 实验组，`--policy-prerouting`）**：
  - [src/pa/scheduler.py](src/pa/scheduler.py) & [src/pa/policy.py](src/pa/policy.py)：实现保守型 `PolicyPreRouter`（含 10 条强制回退红线：高告警、否定/取消/重开反转、命中关注词根、关联已有活跃事项、同名歧义、未解析帧、跨模态冲突、OCR/ASR 置信度 `<0.82`、命中在途提问词等一律退回原有 Stage-B）；跳过即时 Stage-B 的事件完整存入 `PreRoutedItem` 供问答检索与到期汇总，用户中途改规则时由 `_recheck_prerouted()` 自动重判补发并计入 `preroute_backfill_tokens`。
- **测试与口径修正**：
  - 新增 [tests/test_v21_prerouting_and_hardening.py](tests/test_v21_prerouting_and_hardening.py)（共 **195 项 `pytest` 全绿**，内置 [scripts/check_pa_51.py](scripts/check_pa_51.py) 10 项反例自检触发 `0` 项）；
  - 修正文档中 `max_context_tokens` 的 `900 → 600` 笔误、SSE `cached_tokens` 标为 `N/A`、消融表比率差值统一用百分点 `pp`，公开 `parametric_24` 的正向极性覆盖范围并补跑 8 条正负 1:1 双极性低冗余参数化实验。

#### 1.2 核心指标变化对照（单卡 RTX 3090 + `Qwen3.5-9B` + `vLLM 0.26.0` 单槽 `c=1`）

**（A）五分钟持续开环压力测试（`300s` 真实时间到达，预路由主战场）**

| 压测档位 | 对比维度 | `v2.0` (`A-v2`) | `v2.1` 仅修 Bug (`A-fix`) | **`v2.1` 开预路由 (`A-preroute`)** | 变化解读 |
|---|---|---:|---:|---:|---|
| **`light`** (75 事件 + 10 对话) | 全链路逻辑 Token (较 `B0`) | `25,528` (`-7.5%`) | `30,774` (`-29.6%`) | **`7,863` (`+66.9%`)** | **较 `A-fix` 暴降 `74.4%`**，反超 `B0` 省 `66.9%` |
| **`light`** | Stage-B 调用 / 排空耗时 / 饥饿 | `22` 次 / `113,887 ms` / `26` 次 | `32` 次 / **`5,847 ms`** / `2` 次 | **`1` 次 / `5,634 ms` / `0` 次** | **排空缩短 `95.1%`，饥饿清零，`0` 误预路由** |
| **`near_saturated`** (210 事件 + 15 对话) | 全链路逻辑 Token (较 `B0`) | `49,395` (`+14.9%`) | `53,147` (`+8.4%`) | **`16,293` (`+71.9%`)** | **较 `A-fix` 省 `69.3%`**，Stage-B `43 → 3` 次 |
| **`near_saturated`** | 关联提问 TTFT P50 / 饥饿 | `5,176.0 ms` / `24` 次 | `189.0 ms` / `11` 次 | **`189.0 ms` / `0` 次** | **5 秒假性超时彻底消失，饥饿清零** |
| **`overloaded`** (420 事件 + 19 对话) | 全链路逻辑 Token (较 `B0`) | `69,125` (`+35.3%`) | `76,441` (`+28.5%`) | **`23,403` (`+78.1%`)** | **较 `A-fix` 省 `69.4%`**，逼近 80% 目标线 |
| **`overloaded`** | 按时关键召回 / 汇总召回 / 饥饿 | `0.0%` / `100%` / `38` 次 | `5.6%` / `0.0%` / `27` 次 | **`16.7%` / `100%` / `0` 次** | **Stage-B `54 → 3` 次，按时召回追平 `B0`，饥饿清零** |

**（B）`S1–S12` 开发与盲测全集（3 随机种子 × 12 轨迹 = 每组 36 轮）及 8 轨迹正负双极性参数化集**

| 指标 | `B0` 直推基线 | `v2.0` (`A-v2`) | `v2.1` (`A-fix`, `pre=False`) | **`v2.1` (`A-preroute`, `pre=True`)** | 本轮变化结论 |
|---|---:|---:|---:|---:|---|
| `S1–S12` 全链路逻辑 Token (较 `B0` 降幅) | `151,467` (`0%`) | `58,699` (`61.25%`) | `60,478` (`60.07%`) | **`57,320` (`62.16%`)** | `A-preroute` 较 `A-fix` 配对净省 **`+5.22%`**（95% CI `[+0.68%, +11.45%]`） |
| `S1–S12` Stage-B 调用 (`Stage-B` Token) | `0` | `27` (`14,260`) | `25` (`13,265`) | **`18` (`10,578`)** | 抢占重算 `restart_tokens` 同步下降 **`41.0%`** (`5,422 → 3,198`) |
| `S1–S12` 合并 66 轮问答 TTFT P50 / 轨迹均值 | `8,078.5 / 8,724.6 ms` | `3,841.5 / 3,505.6 ms` | **`241.0 / 1,653.0 ms`** | **`747.5 / 1,700.8 ms`** | 消除假性 5 秒屏障后，前台首字响应提速 **`5×~15×`** |
| `S1–S12` 最终关键召回 / 按时关键召回 | `83.33% / 73.61%` | `97.22% / 77.64%` | `96.76% / 62.04%` | **`95.37%` / `60.65%`** | 11/12 场景保持 `100%` 最终召回（`S2` 按时召回 `0%→100%`），但暴露单槽长回答抢占挤占 `S5/S6/S9` `4~6s` 急事时限的真实权衡 |
| `S12` 纯在线依赖推断（无 `related_matters`） | 无关 `4,699 ms` | 无关 `210.7` / 关联 `2,528.7 ms` | 无关 **`125.0`** / 关联 **`887.0 ms`** | 无关 **`125.3`** / 关联 **`889.0 ms`** | 纯自然语言推断分类准确率 **`100%`**，关联等待再降 `64.8%` |
| 8 轨迹正负双极性低冗余参数化集 Token | `~82,440` | 未跑负极性 | `20,294` (Stage-B `20` 次) | **`14,140`** (Stage-B **`0`** 次) | 正负各 `7,070` tok，较 `A-fix` 再省 **`30.32%`**（较 `B0` 省 `~82.8%`） |

- **原始日志位置**：[artifacts/experiments/qwen35_9b_v21_preroute_eval/](artifacts/experiments/qwen35_9b_v21_preroute_eval/) · 详细报告：[docs/experiments/policy-prerouting-ablation.md](docs/experiments/policy-prerouting-ablation.md)

---

### 2. [`v2.0-frozen`] — 第一轮全面防泄漏重构 + `Qwen3.5-9B` 940 轮真机基准版（2026-12-24）

- **Git 标签 / Commit**：`v2.0-frozen`（文档提交 `aaf6132`，940 轮真机实验锁定运行时代码标签 `v2.0-exp-code` / `3f160f0`）
- **本轮为什么要改**：
  - 第一轮对初版 `1132ea8` 审计发现了影响实验可信度的根本问题：提示词与 `WHISPER_INITIAL_PROMPT` 预埋了测试集实体词、文件名泄漏答案、旧评分器 `must_contain_any` 只要命中单个词就算对（答反极性也能满分）、`B0/B2` 问答上下文缺失初始与历史观测导致不公平、复用同一 SQLite 文件存在跨轮污染、校准阈值由打分器自举生成且未真正加载进回放器，以及 `Qwen3-4B` 模型偏小。

#### 2.1 具体修改了哪些代码与实验设计
1. **彻底消除测试集答案泄漏**：清空 `WHISPER_INITIAL_PROMPT`，改写通用领域无关提取提示词，引入单轮不透明别名 `ev#001 / ref#001`，物理隔离 `gold.json` 与 `MockLowConcurrencyBackend`。
2. **重写独立极性/多字段评分器（`src/pa/evaluator.py`）与 `run_id` 数据库分区（`src/pa/store.py`）**：支持否定/恢复/作废子句消歧、一条通知合法覆盖多事项、按可见投递时刻 `delivered_ms` 判定按时召回。
3. **补齐六基线完全公平对照（`B0 / B1 / B2 / B3 / C0 / A`）**：所有基线共享同一感知结果、`initial_matters`、`max_context_tokens = 600` 问答预算与到期汇总义务。
4. **三大核心机制硬化**：独立人工标注集 `C1–C6`（216 事件）校准固定丢弃线 $\hat{\tau}_{0.03} = 0.73502$ 并与负载延后线解耦；按事项独立 `event_time_ms` 水位线 + 取消后重开 + 同名消歧 + 极性条件规则（如仅 CI 失败提醒）；`Prefill/Decode` 异步 socket 中断 + 五动作恢复控制器（`RESUME / RESTART / DISCARD / REROUTE / CORRECT`）。
5. **升级主模型与评测集规模**：主模型升级为单张 24 GB RTX 3090 上的 **`Qwen/Qwen3.5-9B`**（`vLLM 0.26.0`），评测集从 6 条扩展至 **120 条已构建轨迹**（含 `S7–S12` 独立盲测、96 条参数化集与五分钟持续压测），完成 **940 轮真实 GPU 实验**。

#### 2.2 核心指标变化（相对 `v1.0` 旧口径的真实回归与新基准建立）
- **Token 降幅从“旧 6 场景 `74.6%`”回归到更严苛真实的“12 场景混合全集 `61.25%`（单槽）/ `65.16%`（双槽）”**：其中高频冗余洪峰 `S1+S8` 达 **`90.59%`**，24 条正向极性参数化子集达 **`78.50%`**，如实保留零冗余五急事反例 `S5`（`-2.02%`）不删样本。
- **在严格评分器下显著领先无状态基线**：单槽 `S1–S12` 最终关键召回 `B0 83.33% / B2 60.97% → A 97.22%`，问答准确率 `B0 83.33% → A 90.91%`，每 36 轮误打扰从 `B0` 的 `63` 次压降至 **`3` 次**。
- **单测规模**：从 `28` 项扩充至 **`158 passed`** + GPT 10 项离线反例全部清零。
- **原始日志位置**：`artifacts/experiments/qwen35_9b_{c1_main_3rep,c2_dual_slot,c1_ablations,c1_parametric_24,c1_preemption,c1_stress_5min}/` · 详细报告：[docs/experiments/v2-final-report.md](docs/experiments/v2-final-report.md)

---

### 3. [`v1.0-prototype`] — 初版三模态原型与 `Qwen3-4B` 单槽探索（2026-12-23，*历史归档*）

- **Git 标签 / Commit**：`v1.0-prototype`（`1132ea8`，基于 `25aa6e7` 初版链路升级）
- **完成了什么**：从零搭建 Python 异步事件驱动运行时 `pa`，编写多模态生成器产出真实 `.png` 窗口截图与 `.wav` 中文语音，接通 macOS Apple Vision OCR（含 2.2× Lanczos ROI 重验）+ 本地 `whisper.cpp`，并在单张 RTX 3090 + `Qwen3-4B`（`--max-num-seqs 1`）上跑通 `S1–S6` 第一批端到端实验（旧口径 `S1–S6` 逻辑 Token 降幅 `74.6%`，常规场景问答首字 `55~131 ms`，但 `S6` 因全局 `_urgent_semantic_in_flight` 锁阻塞至 `5,740 ms`）。
- **历史归档说明**：该版本存在提示词测试实体泄漏、基线问答上下文不对称、宽松 `must_contain_any` 评分与校准自举等问题，原始记录仅归档于 [docs/experiments/archive/experiment-log-1132ea8.md](docs/experiments/archive/experiment-log-1132ea8.md) 供前后审计溯源，**不再作为有效性能结论引用**。

---

## 三、后续每次上传 GitHub 的标准记录模板（复制追加至第二章顶部）

```markdown
### [vX.Y-名称] — 一句话概括本次改动主题（YYYY-MM-DD）

- **Git 标签 / Commit**：`vX.Y-...`（源码 Commit `xxxxxxx`）
- **本次为什么要改**：（写清楚解决上一版留下的哪个具体问题）
- **具体修改了哪些文件**：
  - `src/pa/...`：...
  - `tests/...`：新增 X 项单测（全量 `pytest` YYY passed）
- **实验环境与范围**：模型 / 显卡 / 并发数 / 跑了哪些场景共多少轮
- **核心指标变化表（上一版 → 本版）**：
  | 指标 | 上一版 (`v...`) | 本版 (`v...`) | 变化幅度 (`%` 或 `pp`) |
  |---|---:|---:|---:|
  | `S1–S12` 逻辑 Token (较 `B0` 降幅) | ... | ... | ... |
  | 最终关键召回 / 按时关键召回 | ... | ... | ... |
  | 问答准确率 / 合并 TTFT P50 | ... | ... | ... |
  | 五分钟压测降幅 / 饥饿次数 | ... | ... | ... |
- **原始日志路径与遗留问题**：`artifacts/experiments/...`
```
