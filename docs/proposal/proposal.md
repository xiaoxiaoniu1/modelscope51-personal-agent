# 课题 5.1 系统架构与算法设计方案（`1.0` / `v1.0.0` Go + Python 双栈正式版 RFC）

**面向低并发模型的 Go + Python 双栈事件驱动 Personal Agent 运行时、多模态流式评测基准与时点记忆边界（ModelScope AIHT2027 · 课题 5.1）**

> **统一核心研究问题**：
> 本地大模型同时只能服务 `1`（至多 `2`）个推理请求时，当后台正在处理多模态信号而用户对话、新消息和规则变更同时到达，系统如何决定**哪些事件值得唤醒模型、哪版事项状态仍有效、被打断的任务该续写/重算/作废，并防止真正紧迫且有效的提醒被单槽挤迟到**？
>
> **双栈架构详解（Go 控制/数据面 + Python AI Agent 面）**：[go-python-dualstack.md](../architecture/go-python-dualstack.md) ｜ **一页纸中文技术方案 PDF**：[ModelScope_5.1_一页技术方案.pdf](ModelScope_5.1_一页技术方案.pdf)

---

## 1. 三个相互支撑的项目方向与上游分工边界（`1.0` Honest Status）

本项目围绕上述统一研究问题在单一仓库内构建三项相互支撑的成果（严格区分**已实现并真机实测**、**初版扩充中**与**开题后规划**）：

| 核心方向 | `1.0`（`v1.0.0`）实际交付与成熟度 | Go 控制/数据面 (`go-daemon/`) & Python 感知/编排面 (`src/pa/`) |
|---|---|---|
| **1. Personal Agent Runtime**<br>（双栈事件驱动运行时） | **已实现 · 完成单卡 RTX 3090 Go 引擎 110 轮 + Python 引擎 447 轮 `Qwen/Qwen3.5-9B` 真机实测**（`442` 项 `pytest` + `5` 个 Go 包 `-race` 全绿） | **Go（6,000+ 行）**：单槽 LST 最小堆抢占网关、优先级继承租约、`context.WithCancel` SSE 流式断连 + Prefix KV Cache 续生、**进槽前新鲜度栅栏（`M2`，`0` Token 作废/改路由）**、五动作恢复、`run_id` 隔离 SQLite WAL 单事务与 CAS `VerifyAndDeliver`；**Python**：三层差分 OCR + `whisper.cpp` 短语音有界重验、216 条独立集 CRC 风险校准门控、`PolicyPreRouter`、按事项独立时间水位线（支持多发言人合并、取消重开、同名消歧）、紧急短提醒与**结构化头+尾汇总（`M3`）** |
| **2. PA-StreamBench (v0.1)**<br>（多模态流式基准） | **初版已发布 · 覆盖公开源与本人五渠道 6.56 万条真实微信分布** | 受控三模态轨迹（`S1–S12` + `96` 参数化集）+ 三源公开适配器（`AmI 2018`、`GroupAssistBench` 前缀、`PITCH`，无真值记 `UNSCORED`）+ 冻结挑战探针 `challenge_v1` + **本人五渠道 `65,625` 条真实微信（私聊 + 课题组/学院/助教/同学 9 群含 `1,769` 张真图、`3` 条真语音）零文本全景骨架** + 脱敏开源题库 [`wechat_burst_v1`](../../benchmarks/streambench/wechat_burst_v1/)（`WX01–WX08`）与三模态群聊题库 [`wechat_group_v1`](../../benchmarks/streambench/wechat_group_v1/)（`WG01–WG06`）+ 离线采集台 `tools/diary.html` |
| **3. Personal Agent Memory**<br>（时点一致性记忆边界） | **查询感知只读时点接口（`M1`）已实测 · 跨天记忆规划中** | Go `QueryMemoryAsOf` 时间点索引查询 + Python `ReadOnlyMemoryView` 按 `(owner, scope, as_of_ms, query_text, budget)` 相关性排序裁剪（不覆盖历史真值）；跨天偏好归纳与 OpenViking 后端对接列为开题后工作 |

### 1.1 与 `Linger`、`PolyStrata` 及 `OpenViking / SuperAgent` 的分工关系
- **与出题方 `Linger` / `PolyStrata` 的边界**：`Linger`（Go 常驻守护进程）已在框架侧实现后台停止信号、确认释放、重入队、槽位保留与固定窗口 `EventSettle`；`PolyStrata` 提供引擎侧解码时间片调度。本项目的 `1.0` Go 守护进程与 Python 编排层不将上述底层机制包装为自创，而是构建**模型无关的业务状态有效性调度层**：在首次进槽前及抢占重获槽位前核验 `(matter_rev, policy_rev)`，联动 `RESUME | RESTART | DISCARD | REROUTE | CORRECT` 五动作恢复与 CAS Outbox。
- **借鉴 `OpenViking` 与 `SuperAgent` 的职责解耦**：采用 `Archive-First`（先归档原始多模态证据与置信度，再由门控/预路由决定是否唤醒大模型）与 `Freshness Fence`（发送前按事项与策略版本原子复核），全程保持零外部向量库或重型数据库依赖。

---

## 2. 三模态信号处理、五渠道真实微信分布与防泄漏契约

1. **五渠道研究生真实 IM 流与公开流（文本/卡片/多发言人 `.jsonl`）**：
   - 基于本人 `65,625` 条真实微信导出统计（[wechat_multichannel_stats.json](../../benchmarks/streambench/wechat_multichannel_stats.json)，`0` 中文字符入库）刻画真实噪声结构：私聊入站 `<=10s` 连发占 **`44.94%`**、同学闲聊群高达 **`49.11%`**（5 分钟 `P99=29`），课题组群含密集 `@`（`13.88%`）与 `"收到/+1"` 附和风暴；同时支持 `AmI 2018`（`176,195` 条通知）× `GroupAssistBench` 字节截断前缀半合成流。
2. **窗口截图与群海报/通知卡（图像模态 `.png/.jpg`）**：
   - Tier-1 SHA-256 像素帧去重 → Tier-2 本机 `Apple Vision`（Linux 回退跨平台 OCR）文本帧差 → Tier-3 低置信数字/代码行 `2.2×` Lanczos 局部重检（在 23 张真实微信群截图私测中实触发 `9` 次 Tier-2 跳过与 `9` 次 Tier-3 重检）。
3. **语音留言与外接音频（音频模态 `.wav`）**：
   - 16kHz 单声道 RMS VAD 静音裁剪 + 本地 `whisper.cpp`（零测试实体提示词）+ 短于 `6s` 且最低词元置信度 `< 0.30` 的音频按比例收缩 `--audio-ctx` 有界二次重验（绝不硬编码同音词替换）。
4. **防泄漏契约**：
   - 所有事件进入模型前统一映射为单轮不透明别名（`ev#001 / ref#001`），Go 网关与 Python 层双重脱敏校验；运行时物理隔离 `gold.json` 与离线 `related_matters` 字段。

---

## 3. `1.0` Go + Python 双栈架构与低并发调度流水线

```mermaid
flowchart LR
    subgraph In["1. 多模态高频输入"]
        S1["私聊/多人群聊流 (.jsonl)"]
        S2["窗口截图/群海报 (.png)\n三层差分 OCR + 2.2x ROI"]
        S3["语音留言 (.wav)\nVAD + whisper.cpp 短语音重验"]
        CH["前台实时提问 & 自然语言改规则"]
    end

    subgraph Py["2. Python AI 感知与语义归约面 (src/pa/)"]
        GATE["CRC 独立集校准门控 (τ_drop=0.735)\n+ 免打扰 PolicyPreRouter"]
        RED["按事项独立 event_time 水位线状态机\n多发言人合并 · 取消重开 · 同名消歧\n+ 紧急短提醒 + M3 结构化头+尾汇总"]
        MEM["M1 查询感知时点记忆视图\nReadOnlyMemoryView (as_of_ms)"]
    end

    subgraph Go["3. Go 高并发控制与事务数据面 (go-daemon/)"]
        GW["单槽 LST 最小堆抢占网关\n优先级继承租约 + Aging 防饥饿\ncontext.WithCancel SSE 毫秒断连"]
        REC["M2 进槽前 0-Token 新鲜度栅栏\n+ 五动作恢复状态机 + Prefix 续生"]
        DB["run_id 隔离 SQLite WAL 事务\nCommitMatterAndOutbox + CAS 投递"]
    end

    S1 & S2 & S3 --> GATE --> RED --> MEM
    CH --> GATE & MEM
    RED & MEM <-->|"Unix Socket / NDJSON"| GW
    GW --> REC --> LLM["Qwen/Qwen3.5-9B\nvLLM (C=1..2)"]
    GW & REC <--> DB
```

---

## 4. `1.0` 真机实测总览与诚实边界（`Qwen/Qwen3.5-9B` · `vLLM 0.26.0` · `Mock=0`）

1. **Go 守护进程（`--runtime-engine go`）单卡 RTX 3090 物理单槽（`--max-num-seqs 1`）110 轮同批成对实测**：
   - **本人真实微信原速流（30 轮，`UNSCORED`，零原文纯数字账本）**：私聊 8 分层窗逻辑 Token 较同批 `B0` 省 **`82.75%`**（`25,237 → 4,353`，`P99` 插问首字延迟 `3,031 → 188 ms`）；4 类真实群聊 `23` 张真图+`1` 条真语音 7 窗总省 **`57.65%`**（其中 **`research_lab` 课题组群省 `82.08%`**，插问首字 P50 `338 → 183 ms`、排空 P50 `4.62 → 2.61 s`）。
   - **公开脱敏微信私聊与三模态群聊题库（28 轮）**：`wechat_burst_v1`（`WX01–WX08`）省 **`68.00%`** Token，原判按时召回宏平均 `87.50%`（`6/7` vs `B0 5/7`），对称空格规范召回与规范 QA 均达 **`7/7 (100%)`**；`wechat_group_v1`（`WG01–WG06`）省 **`55.88%`**（表情包群省 `85.04%`、附和群省 `70.59%`），**问答准确率 `5/5 (100%)`**、问答 TTFT P50 `2,487.5 → 514.0 ms`（`4.8×`），按时召回 `4/5`（与 `B0` 持平，唯一失分系真实 `whisper.cpp` 同音字 `"报告听"`）。
   - **受控三模态与挑战集（52 轮）**：`parametric8` 省 **`85.67%`** Token（`83,072 → 11,901`），**问答 TTFT P50 从 `23,008.0 ms` 降至 `169.0 ms`（`136.1×`）**，原判最终召回 `0/12 → 11/12`（规范 `12/12`）；`S1–S12` 单种子省 `58.22%`（TTFT P50 `11,415 → 776.5 ms` `14.7×`，最终召回 `95.83%`，QA `86.36%`）；`challenge_v1` 规范召回 `5/5 (100%)`。110 轮累计触发 **`27` 次真实 Go SSE 抢占、`13` 次 `vLLM` 前缀续写与 `7` 次进槽前 `0` Token 作废**。
2. **Python 引擎 `M1+M2+M3` 128 轮成对评测与 `v2.2` 319 轮三种子基准**：
   - 单种子 `S1–S12` 上 `A-v23-m3` 达成 **`28/28 (100%)` 严格按时召回**（省 `63.06%`）；3 种子 180 轮 `S1–S12` 省 **`69.11%`**（`S1+S8` 洪峰省 **`89.59%`**），三档五分钟持续压测省 **`72.62%~80.29%`** 且 **`41/41 (100%)` 按时、`0` 误打扰、`0` 饥饿**。
3. **诚实披露的差距与开题后计划**：
   - 含零冗余五急事反例的 `S1–S12` 混合全集逻辑 Token 降幅目前为 `58.22%~69.11%`（尚未跨过 `80%` 目标线），真实短语音同音误识仍影响局部提醒/汇总，且急事中途撤销时提前短提醒会产生需事后更正的打扰。开题后将推进 14 天个人盲测、基于截止期剩余裕度（Deadline Slack）的有界让位调度、跨天记忆演进及 Mac 端侧 `llama.cpp / PolyStrata` 与实时麦克风评测。
