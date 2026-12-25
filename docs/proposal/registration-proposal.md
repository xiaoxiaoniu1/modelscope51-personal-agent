# ModelScope AI 公开赛 2027 · 课题 5.1 报名表最终提案（`v2.2` 实测定稿）

**报名表问题**：*“为什么选择这个课题？以及你的初步提案”*

**申请人背景与项目链接**：
- 南京农业大学统计学本科，北京邮电大学人工智能硕士研究生（单人参赛）
- 个人 GitHub：<https://github.com/xiaoxiaoniu1>（公开项目：`OmniDesk`、`PulseFeed`）
- 本课题开源原型仓库：<https://github.com/xiaoxiaoniu1/modelscope51-personal-agent>
- 开题一页中文技术方案 PDF（与报名正文分开交付）：[ModelScope_5.1_一页技术方案.pdf](ModelScope_5.1_一页技术方案.pdf)

> [!TIP]
> 以下三个版本均采用真实自然的学生第一人称表达，清晰划分与 `Linger`、`PolyStrata`、`OpenViking / SuperAgent` 的能力分工，如实标注三项核心成果的当前成熟度及混合全集尚未达 `80%` 的差距，正文中的**每一个数字均可在文末核查表中直接定位到 `artifacts/experiments/qwen35_9b_v22_eval/` 原始日志**。推荐直接复制提交**“版本二（推荐提交版，788 字符）”**（本地工作区亦同步导出了可直接粘贴的纯文本副本 `ModelScope_5.1_最终报名表正文.txt`）。

---

## 版本一：精简版（正文 332 字符，不含换行 331 字符）

我本科就读于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生（单人参赛）。低并发下模型一次只处理1个请求，后台写提醒时用户插话或改免打扰规则，续算过期任务会堵住急事，故选课题5.1。
借鉴Linger让位、PolyStrata时间片与OpenViking归档门控分工，我搭建原型（github.com/xiaoxiaoniu1/modelscope51-personal-agent），含运行时、PA-StreamBench公开流初版与只读记忆接口。Qwen3.5-9B单并发实测12混合场景省69.11% Token（洪峰省89.59%），按时召回72/84，五分钟压测省72.62%~80.29%且41/41按时。后续做14天个人试点并向80%推进。

---

## 版本二：推荐提交版（正文 788 字符，不含换行 782 字符，建议直接粘贴提交）

我本科就读于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生，单人参赛。做对话和信息流项目时，我对一个问题产生了兴趣：当模型一次只能处理1个请求，助手还在后台写内容，用户就插话或改了免打扰规则，做了一半的工作哪些该留、哪些该停？续算过期提醒会把急事堵在后面，这是我选课题5.1的原因。

研读Linger停止让位、PolyStrata时间片调度及OpenViking与SuperAgent先归档证据后门控唤醒的分工后，我想重点解决业务状态变化下的取舍。如用户说“只提醒面试变化，其他消息晚点汇总”，群聊和截图先改期，语音再次更新，用户中途插话追问，助手要在单并发下判断哪版事实仍有效、中断任务该续写、重算还是作废，并防止急事迟到。

我在同一Python仓库（github.com/xiaoxiaoniu1/modelscope51-personal-agent）推进三项工作：①事件运行时原型，含独立集校准门控、免打扰预路由、事项版本防旧、五动作恢复及单槽忙时的确定性紧急短提醒；②PA-StreamBench初版，含三模态回放、AmI与GroupAssistBench公开流五分钟窗（无真值记UNSCORED）及6探针冻结挑战集；③按时点只读记忆接口（跨天记忆规划中）。

Qwen3.5-9B（vLLM 0.26.0）单并发同批实测：12混合场景三次重复下，逻辑Token较逐条调用省69.11%（两洪峰省89.59%，混合集距80%差10.89个百分点），最终召回96.53%（78/84），短提醒将按时召回提至88.19%（72/84）；8条配对补测省82.47%（原评分7/12，空格规范12/12）；五分钟压测省72.62%~80.29%且41/41按时，但急事中途撤销时提前短提醒会产生需更正的打扰。后续我将做14天个人试点，研究按剩余时限有界让位并补齐端侧与麦克风实测。

---

## 版本三：详细版（正文 1,185 字符，不含换行 1,179 字符）

我本科毕业于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生，单人参赛（曾独立开发OmniDesk与PulseFeed）。个人设备部署常驻助手时显存常限1~2个并发槽位；群聊、截图和语音持续到达而用户随时插话或改免打扰规则时，续算过期提醒既费Token又会堵住急事。统计学背景使我习惯用独立校准集、无真值留空和配对置信区间检验边界，故选课题5.1。

研读开源项目后我明确了分工：Linger已具备停止确认、重入队、槽位保留与固定窗口合并，PolyStrata提供解码时间片调度，OpenViking与SuperAgent展示了“先归档证据、后门控唤醒、发送前核验时效”的解耦。我聚焦的问题是：低并发助手后台推理时，对话、新事件和规则变更同时到达，如何决定唤醒谁、生效哪版状态、中断任务该续写/重算/作废，并防止急事迟到？如用户说“只提醒面试变化，其他晚点汇总”，群聊与截图先改期、语音再更新且用户插话追问，助手须仅送达最新有效版本并在结束后交付汇总。

我在单仓库（github.com/xiaoxiaoniu1/modelscope51-personal-agent，282项测试通过）推进三项成果：①Personal Agent Runtime（原型已实测）：接入文本、截图OCR与本地whisper.cpp（含低置信短语音有界重验），结合216条独立标注校准门控、免打扰预路由、按事项时间水位线、五动作恢复及单槽忙时的确定性紧急短提醒；②PA-StreamBench初版（已发布并扩充中）：整合受控回放、AmI 2018通知窗（176,195条，五分钟非空窗P50/90/95为3/17/29条）与GroupAssistBench前缀半合成流（无真值记UNSCORED）、PITCH试验、6探针冻结挑战集及离线采集台diary.html；③Personal Agent Memory（最小只读接口已单测）：按用户、作用域与时点只读规则和快照，跨天记忆与OpenViking后端列为规划。

Qwen/Qwen3.5-9B（vLLM 0.26.0，单并发C=1，五方案同批319轮，Mock=0）实测：S1-S12三次重复下，逻辑Token较同批逐条调用省69.11%（较不开短提醒再省14.27%，洪峰省89.59%，混合集距80%差10.89个百分点），最终召回96.53%（78/84），按时召回88.19%（72/84），汇总100%（21/21），问答首字中位数398.0ms；8条补测省82.47%（原评分0/12→7/12，空格规范提醒12/12、问答8/8）；公开五分钟窗省68.49%；五分钟压测省72.62%~80.29%且41/41按时、0饥饿，但急事中途撤销时提前短提醒会增加需更正的打扰（误打扰9→12）。12.26-01.09我将做14天个人试点（01.02冻结代码，后7天盲测），研究按剩余时限有界让位向80%推进，并补齐Mac端侧与麦克风评测。

---

## 附：推荐报名正文逐数字对账核查表（Digit-to-Log Verification Table）

| 正文出现的数字 / 表述 | 精确未舍入原数与计算公式 | 对应仓库文件 / 原始日志定位 |
|---|---|---|
| `1个请求` / `单并发` | `PriorityModelGateway(concurrency=1)`，服务端核验 `Running <= 1` | `artifacts/experiments/qwen35_9b_v22_eval/s1_s12_runs.jsonl` (`"concurrency": 1`) |
| `6探针冻结挑战集` | `ch01`..`ch06` 共 6 个先冻结后跑分挑战目录 | `benchmarks/streambench/challenge_v1/` & `challenge_v1_runs.jsonl` |
| `Qwen3.5-9B（vLLM 0.26.0）` | `"model_id": "Qwen/Qwen3.5-9B"`, `vllm-0.26.0` (`Mock=0`) | `artifacts/experiments/qwen35_9b_v22_eval/metadata.json` |
| `12混合场景三次重复` | `S1–S12` × 种子 `51, 52, 53` = 每方案 `36` 轮（5 方案共 `180` 轮） | `artifacts/experiments/qwen35_9b_v22_eval/s1_s12_runs.jsonl` |
| `省69.11%` | `1 - 46,594 / 150,834 = 0.691090868...` (`A-short` vs 同批 `B0`) | `artifacts/experiments/qwen35_9b_v22_eval/summary_s1_s12.json` |
| `两洪峰省89.59%` | `S1 + S8`：`1 - 5,331 / 51,195 = 0.895868737...` (`A-short` vs 同批 `B0`) | `s1_s12_runs.jsonl` (`s1_lab_meeting_storm` + `s8_sustained_burst_multi_chat`) |
| `距80%差10.89个百分点` | `80.00% - 69.109087% = 10.890913%` (`10.89 pp`) | `summary_s1_s12.json` (`0.80 - token_saving_vs_same_batch_b0`) |
| `最终召回96.53%（78/84）` | 轨迹宏平均 `34.75 / 36 = 96.5278%`；事项微平均 `(84 - 6) / 84 = 78/84` | `artifacts/experiments/qwen35_9b_v22_eval/summary_s1_s12.json` |
| `按时召回提至88.19%（72/84）` | 轨迹宏平均 `31.75 / 36 = 88.1944%`；事项微平均 `72 / 84 = 85.7143%` | `artifacts/experiments/qwen35_9b_v22_eval/summary_s1_s12.json` |
| `8条配对补测省82.47%` | `p001..p059` 真实 ASR：`1 - 14,441 / 82,364 = 0.82466854...` | `artifacts/experiments/qwen35_9b_v22_eval/summary_parametric8_real_asr.json` |
| `原评分7/12，空格规范12/12` | 原评分器 `on_time_count = 7 / 12`；`spacing_diag_micro_eventual = 12 / 12` | `artifacts/experiments/qwen35_9b_v22_eval/summary_parametric8_real_asr.json` |
| `五分钟压测省72.62%~80.29%` | `light`: `1 - 6511/23776 = 72.615%`；`near`: `1 - 13575/58047 = 76.614%`；`overloaded`: `1 - 21068/106899 = 80.292%` | `artifacts/experiments/qwen35_9b_v22_eval/stress_300s_runs.jsonl` |
| `41/41按时` | 三档压测 `critical_opportunities = 9 + 14 + 18 = 41`，`A-short` `on_time_count = 41` | `artifacts/experiments/qwen35_9b_v22_eval/summary_stress_300s.json` |
| `14天个人试点` | 计划窗口 `2026-12-26` 至 `2027-01-09`（共 14 天，`01-02` 冻结，尚未采集） | `docs/benchmarks/pa-streambench-datacard.md` & [tools/diary.html](../../tools/diary.html) |
