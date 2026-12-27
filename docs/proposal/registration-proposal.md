# ModelScope AI 公开赛 2027 · 课题 5.1 报名表最终提案（`1.0` / `v1.0.0` 双栈实测定稿）

**报名表问题**：*“为什么选择这个课题？以及你的初步提案”*

**申请人背景与项目链接**：
- 南京农业大学统计学本科，北京邮电大学人工智能硕士研究生（单人参赛）
- 个人 GitHub：<https://github.com/xiaoxiaoniu1>（公开项目：`OmniDesk`、`PulseFeed`）
- 本课题开源原型仓库（`1.0` Go + Python 双栈正式版）：<https://github.com/xiaoxiaoniu1/modelscope51-personal-agent>
- 开题一页中文技术方案 PDF（与报名正文配套）：[ModelScope_5.1_一页技术方案.pdf](ModelScope_5.1_一页技术方案.pdf)

> [!TIP]
> 以下三个版本均采用真实自然的学生第一人称表达，清晰划分与 `Linger`、`PolyStrata`、`OpenViking / SuperAgent` 的能力分工，如实体现 **`1.0` Go + Python 双栈架构**、**本人五渠道 `65,625` 条真实微信多模态流与公开脱敏题库验证**，以及混合全集尚未达 `80%` 的真实差距；正文中的**每一个数字均可在文末核查表中直接定位到 `artifacts/experiments/` 与 `benchmarks/streambench/` 原始账本**。推荐直接复制提交**“版本二（推荐提交版，含换行 797 字符 / 不含换行 793 字符）”**（本地工作区亦同步导出了可直接粘贴的纯文本副本 `ModelScope_5.1_最终报名表正文.txt`）。

---

## 版本一：精简版（正文 358 字符，不含换行 357 字符）

我本科就读于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生（单人参赛）。低并发下模型一次只处理1个请求，后台处理消息时用户插话或改免打扰规则，续算过期提醒会堵住急事，故选课题5.1。
对齐Linger让位、PolyStrata时间片与OpenViking归档门控分工，我搭建Go+Python 1.0双栈原型（github.com/xiaoxiaoniu1/modelscope51-personal-agent），含双栈运行时、PA-StreamBench（公开流+本人65,625条五渠道微信零文本骨架与脱敏题库）和时点只读记忆。Qwen3.5-9B单并发实测真实微信私聊窗省82.75%、课题组群窗省82.08%，12混合场景省69.11%，五分钟压测省72.62%~80.29%且41/41按时。

---

## 版本二：推荐提交版（正文 797 字符，不含换行 793 字符，严格控制在 800 字符内）

我本科就读于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生，单人参赛。做对话项目时我发现：本地模型一次只处理1个请求，助手还在后台处理群消息，用户就插话或改了免打扰规则，做一半的工作哪些该留、哪些该停？续算过期提醒会把急事堵迟到，这是我选课题5.1的原因。

研读Linger停止让位、PolyStrata时间片与OpenViking先归档后门控分工后，我聚焦业务状态变化下的取舍，在仓库（github.com/xiaoxiaoniu1/modelscope51-personal-agent）完成1.0版Go+Python双栈预研：①双栈运行时（442项测试与Go竞态通过），Go守护进程管单槽抢占网关、SSE断连续写、进槽前新鲜度检查与SQLite事务投递，Python管截图OCR、whisper.cpp短语音重验、独立集校准门控、免打扰预路由、事项防旧与紧急短提醒；②PA-StreamBench初版，含AmI与GroupAssistBench公开流（记UNSCORED），并基于本人65,625条五渠道微信（私聊+课题组等9群）零文本分布构建脱敏私聊与三模态群聊题库；③查询感知时点只读记忆（跨天记忆规划中）。

Qwen3.5-9B单并发实测：单卡3090跑Go引擎110轮，真实微信私聊窗省82.75% Token、课题组真图群窗省82.08%（7群窗总省57.65%），公开私聊与群聊题省68.00%与55.88%，8条配对集省85.67%且问答首字中位数23.0s→169ms；12混合场景三次重复省69.11%（洪峰省89.59%，距80%差10.89个百分点），按时召回72/84，五分钟压测省72.62%~80.29%且41/41按时。当前短语音同音误识仍影响局部提醒，急事撤销时短提醒需更正；开题后将研究剩余时限有界让位冲刺80%，补齐跨天记忆与端侧实测。

---

## 版本三：详细版（正文 1,219 字符，不含换行 1,213 字符）

我本科毕业于南京农业大学统计学专业，现为北京邮电大学人工智能硕士研究生，单人参赛（曾开发OmniDesk与PulseFeed）。个人设备常驻助手常限1~2个并发槽位；群聊、截图和语音持续到达而用户随时插话或改免打扰规则时，续算过期提醒既费Token又堵住急事。统计学背景使我习惯用独立校准集、无真值留空和配对置信区间检验边界，故选课题5.1。

研读开源项目后我明确分工：Linger（Go守护进程）已具备停止确认、重入队、槽位保留与固定窗口合并，PolyStrata提供解码时间片调度，OpenViking与SuperAgent展示了“先归档证据、后门控唤醒、发送前核验时效”的解耦。我聚焦低并发后台推理时，对话、新事件和规则变更同时到达，如何决定唤醒谁、生效哪版状态、中断任务该续写/重算/作废，并防急事迟到。

我在单仓库（github.com/xiaoxiaoniu1/modelscope51-personal-agent，442项pytest与5个Go包-race全绿）推进三项1.0成果：①Go+Python双栈运行时：6,000余行Go守护进程负责单槽抢占网关、SSE断连续生、进槽前0 Token新鲜度栅栏、五动作恢复及run_id隔离SQLite事务CAS投递；Python接入差分OCR与whisper.cpp短语音重验，结合216条独立标注校准门控、免打扰预路由、事项独立时间水位线、紧急短提醒与结构化汇总；②PA-StreamBench初版：整合受控三模态集、AmI与GroupAssistBench五分钟窗（记UNSCORED）、PITCH、6探针挑战集，以及本人65,625条五渠道微信（私聊56,956条+9群8,669条含1,769张图、3条语音）零文本骨架与脱敏题库WX01-WX08、三模态群聊题库WG01-WG06；③查询感知时点只读记忆（跨天记忆规划中）。

Qwen3.5-9B（vLLM 0.26.0，C=1，Mock=0）实测：①单卡3090（--max-num-seqs 1）跑Go引擎110轮：真实微信私聊8窗省82.75% Token，7个真图真语音群窗总省57.65%（课题组群省82.08%，零原文入库），公开题WX01-WX08省68.00%（规范召回与问答均7/7）、WG01-WG06省55.88%（问答5/5，按时4/5追平B0，唯一失分系真实Whisper同音字），parametric8省85.67%且问答首字中位数23,008→169ms，触发27次SSE抢占与13次续写；②319轮三种子评测中，S1-S12省69.11%（洪峰省89.59%，距80%差10.89个百分点），最终召回96.53%（78/84）、按时88.19%（72/84），五分钟压测省72.62%~80.29%且41/41按时。开题后将推进14天盲测、有界让位冲刺80%、跨天记忆及端侧实测。

---

## 附：推荐报名正文逐数字对账核查表（Digit-to-Log Verification Table）

| 正文出现的数字 / 表述 | 精确未舍入原数与计算公式 | 对应仓库文件 / 原始日志定位 |
|---|---|---|
| `1个请求` / `单并发` | `PriorityModelGateway(concurrency=1)` & `vLLM --max-num-seqs 1` | `artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/metadata_*.json` |
| `442项测试与Go竞态通过` | `uv run pytest -q` → `442 passed`；`go-daemon` 5 个包 `go test -race` 全部 `ok` | `tests/` & `go-daemon/internal/*/*_test.go` |
| `65,625条五渠道微信（私聊+课题组等9群）` | 私聊 `56,956` + 9 个群聊 `8,669`（含 `1,769` 张图、`3` 条语音）= `65,625`（全文件 0 中文字符） | `benchmarks/streambench/wechat_multichannel_stats.json` (`grand_total_messages`) |
| `单卡3090跑Go引擎110轮` | 公开集 `24+16+12+16+12 = 80` 轮 + 私聊真流 `16` 轮 + 群聊真流 `14` 轮 = `110` 轮 (`Mock=0`) | `artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/` + 两个 `*_numeric/` 目录 |
| `真实微信私聊窗省82.75%` | `1 - 4,353 / 25,237 = 0.827515...`（`P50/90/95/99` 8 窗 `1.0x` 原速，`UNSCORED`） | `artifacts/experiments/qwen35_9b_v10_wechat_pilot_numeric/summary_wechat_pilot_numeric.json` |
| `课题组真图群窗省82.08%（7群窗总省57.65%）` | `research_lab`: `1 - 830 / 4,632 = 0.820812`；7 窗总计 `1 - 7,185 / 16,964 = 0.576456` | `artifacts/experiments/qwen35_9b_v10_wechat_group_multimodal_numeric/summary_wechat_group_multimodal_numeric.json` |
| `公开私聊与群聊题省68.00%与55.88%` | `WX01–WX08`: `1 - 8,333 / 26,042 = 0.680017`；`WG01–WG06`: `1 - 5,444 / 12,340 = 0.558833` | `qwen35_9b_v10_go_dualstack_eval/summary_batch5_*.json` & `summary_batch6_*.json` |
| `8条配对集省85.67%且问答首字中位数23.0s→169ms` | `parametric8`: `1 - 11,901 / 83,072 = 0.856739`；`pooled_chat_ttft_p50_ms`: `23,008.0 → 169.0 ms` | `artifacts/experiments/qwen35_9b_v10_go_dualstack_eval/summary_parametric8_real_asr.json` |
| `12混合场景三次重复省69.11%（洪峰省89.59%，距80%差10.89个百分点）` | `S1–S12` 3 种子：`1 - 46,594 / 150,834 = 69.11%`；`S1+S8`: `89.59%`；`80.00% - 69.11% = 10.89 pp` | `artifacts/experiments/qwen35_9b_v22_eval/summary_s1_s12.json` |
| `按时召回72/84` | `S1–S12` 3 种子共 `84` 次关键机会，`A-short` 按时送达 `72/84`（宏平均 `88.19%`，最终 `78/84` / `96.53%`；注：单种子 `A-v23-m3` 进化至 `28/28`） | `artifacts/experiments/qwen35_9b_v22_eval/summary_s1_s12.json` & `qwen35_9b_v23_m2_m3_eval/summary_batch1_s1_s12_seed51_live.json` |
| `五分钟压测省72.62%~80.29%且41/41按时` | `light/near/overloaded` 省 `72.62% / 76.61% / 80.29%`，`on_time_count = 41 / 41`，饥饿 `0` | `artifacts/experiments/qwen35_9b_v22_eval/summary_stress_300s.json` |
