# PA-StreamBench v0.1 数据卡

- **魔搭社区（ModelScope）公开数据集镜像（MIT，与本 GitHub 仓库双向互链）**：<https://modelscope.cn/datasets/znwhyxb/PA-StreamBench>

| 数据层 | 时间和内容 | 允许报告的结果 |
|---|---|---|
| 公开来源半合成流 | AmI 通知到达时间配腾讯或 PITCH 会话前缀 | UNSCORED。输入量、逻辑 Token、排队、排空和饥饿次数 |
| 本机观察簿 v1 | 本人脱敏记录的半小时窗口，音频和截图仅取文字转述 | UNSCORED。另记覆盖时长和缺失情况，有有效问答时报告首字延迟 |
| [challenge_v1](../../benchmarks/streambench/challenge_v1/) | 6 条原创中文文本探针，含一对相同输入、不同策略的对照 | 严格评分，空格诊断单列。结果限于这些探针 |
| [wechat_real_burst_stats.json](../../benchmarks/streambench/wechat_real_burst_stats.json) + `wechat_pilot` (`8` 窗 `1.0x` + **`60` 窗 `6.0x` 原比例扩测**) | 本人 91.2 天 56,956 条真实微信私聊零文本时间/类型骨架 + 本地私有 `60` 分层窗（`P50/75/90/95/98/99 × 10` 共 `690` 条入站）与 `8` 窗 `1.0x` 回放 | UNSCORED（纯数字成本、门控过滤率、洪峰插问延迟与排空，零原文入库） |
| [wechat_multichannel_stats.json](../../benchmarks/streambench/wechat_multichannel_stats.json) + `wechat_group_pilot` (`7` 窗 `1.0x` + **`74` 窗 `raw_unclipped` 扩测**) | 本人 1 私聊 + 9 研究生群聊共 65,625 条消息（含 1,769 张真群图、3 条真语音）五渠道零文本全景骨架 + **`74` 真实群窗（`43` 多模态窗 + `31` `>=3` 人讨论窗，共 `47` 窗 `>=3` 发言人、`665` 条消息、`116` 真群图 + 全部 `3` 真语音，未裁剪原始时间比例 `raw_unclipped`）**仓库外临时目录实跑 Vision OCR / `whisper.cpp` 回放 | UNSCORED（纯数字成本、三层差分 OCR 计数、非 LLM 过滤率与抢占延迟，零中文字符、零原媒体入库） |
| [wechat_burst_v1](../../benchmarks/streambench/wechat_burst_v1/) | 基于零文本真实微信私聊连发骨架（`P50..P99`）脱敏编写并 SHA-256 冻结的 8 道公开评测题（`WX01–WX08`） | 严格评分，空格诊断单列，可通过 `scripts/build_wechat_burst_v1.py --verify` 确定性复核 |
| [wechat_group_v1](../../benchmarks/streambench/wechat_group_v1/) | 基于零文本研究生群聊多发言人骨架脱敏编写并 SHA-256 冻结的 6 道公开三模态群聊评测题（`WG01–WG06`，含独立渲染 `.png` 卡片/海报与 `.wav` 普通话语音，`requires_live_perception=true`） | 严格评分，实跑 Vision OCR + `whisper.cpp`，可通过 `scripts/build_wechat_group_v1.py --verify` 确定性复核 |

三层均设置 `counted_in_suite=false` 和 `requires_live_perception=false`，与 S1–S12 独立。没有实测 OCR、ASR 或真实设备联合分布。不同语种、不同策略、真人流与合成流分别报告。

## 来源与版本

[公开审计结果](../../benchmarks/streambench/public_stats.json)只含聚合统计、内容哈希和许可摘要。以下 SHA-256 对应原始文件字节。AmI 和 PITCH 加载前强制校验，腾讯按实读文件记录两个哈希。腾讯缓存没有可核实的提交号，以文件哈希固定快照。

| 上游与文件 | SHA-256 | 许可与引用 |
|---|---|---|
| [AmI 2018](https://github.com/komis1/ami2018-notifications/tree/c1332403411eb60b73f9321841637035598aab85) · `ami2018_notifications.sql.zip` | `214c40433a118eba1d6caf986b3fa5bcb690eb725203997a8c7f31b3840e5594` | [上游仓库](https://github.com/komis1/ami2018-notifications)标为 GPL-3.0。README 说明数据可使用，学术使用请引用 Komninos、Frengkou 与 Garofalakis (2018)，*Predicting User Responsiveness to Smartphone Notifications for Edge Computing* |
| [PITCH](https://github.com/Social-Futures-Lab/pitch/tree/6413b59ac9eca1e056c192a786f059076f91cb74/data) · `pitch-benchmark-data.json` | `02684a4355eb3bf716fe157a66330d2241233504ebe630b8870f263e08a14471` | [MIT](https://github.com/Social-Futures-Lab/pitch#license)，© 2026 PITCH Benchmark Contributors。引用 *When Should AI Chime In? Benchmarking Timely Contribution of Proactive Agents in Multi-Party Chat* |
| [Tencent GroupAssistBench](https://huggingface.co/datasets/tencent/GroupAssistBench) · `dataset/contexts.json` | `e92559be90323cbee2a2d5eacab8cab8c8c7938d345728c0388424140fbcfb9f` | © 2026 Tencent，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。署名、保留许可和改动说明，仅限非商业使用 |
| 同一腾讯数据集的 `dataset/cutoffs.json` | `467ee0cea8e3c486e93b1727f696cfde36307ca100ee40f8d1c5b52f4db3cb9e` | 同上。只用各群最早的截止轮次 |

AmI 固定提交为 `c1332403411eb60b73f9321841637035598aab85`，PITCH 固定提交为 `6413b59ac9eca1e056c192a786f059076f91cb74`。本项目的代码许可不覆盖第三方数据。

## 复算与去重

**AmI** 从 ZIP 内的 `elton_notifications.sql` 按行提取用户、秒、通知编号、应用，保留原行顺序，不执行 SQL，不解压落盘。14 位用户按 `(user_id, timePosted // 300)` 分桶，各有自己的固定五分钟时间轴。仅统计非空窗口，分位数取排序后第 `ceil(p × N)` 个值。没有记录的时段无法判断是否在线。

| 口径 | 行数 | 非空窗口 | P50 | P90 | P95 | P99 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 | 176,195 | 19,320 | 3 | 17 | 29 | 122 | 657 |
| 同人、同秒、同通知编号、同应用折叠 | 142,384 | 19,320 | 2 | 12 | 19 | 103 | 305 |

折叠可能合并真正更新，仅用于敏感性分析。生成流采用原始窗口，按秒稳定排序，同秒不去重、不加抖动。原始窗口中至少有 75、210、420 条的分别为 270、146、4 个，最后一档仅来自一人。这个小样本不能代表当前设备总体。

**腾讯** 仅使用上下文和截止表。对每个群取所有 `<group_id>-*` 键的最小截止值，只解码轮次严格小于该值的会话前缀。第一轮须为 0 或 1，遇跳号即停止，不补齐、不续接。文件级哈希覆盖全部字节，未来轮次正文不进入 JSON 解码或模型。50 群共保留 3,141 轮，能提供 3、17、29 轮前缀的群分别有 44、32、28 个。自动查找同目录的 `cutoffs.json` 或同前缀的 `tencent_cutoffs.json`。截止表存在但缺群时拒绝生成。没有截止表时记录 `cutoff_enforced=false`，这种试跑不能声称遵守原题边界。全程不加载题目、答案、评价标准或画像。

**PITCH** 对重复的 `conversation_id` 先核对内容再合并，共 35 场、2,194 轮。候选与判断仅做描述统计。384 条候选共 1,091 条判断，其中 37 条同时有人赞成和反对发言。374 条有至少两名赞成者，其中 55 条的可接受闭区间交集为空，即最大起点大于最小终点。群体发言偏好无法充当个人提醒金标。

[旧集去重清单](../review/v21-audit-and-v22-plan.md)另列 120 条正式轨迹的 Git blob 统计。PNG 共 153 份、97 种内容，WAV 共 115 份、21 种内容。96 条参数化变体仅含 48 种 PNG 和 2 种 WAV。文件数量不能当成独立观测数。

## 生成与回放

在仓库根目录执行，`CACHE` 指向自行取得的上游文件。每个输出目录须为 Git 仓库外的新目录。

```sh
CACHE=/path/to/public_data_cache
OUT="$HOME/pa-streambench-local"
uv run python scripts/streambench_audit.py --ami "$CACHE/ami.zip" --pitch "$CACHE/pitch.json" \
  --tencent "$CACHE/tencent_contexts.json" --cutoffs "$CACHE/tencent_cutoffs.json"
uv run python scripts/streambench_prepare.py public --ami "$CACHE/ami.zip" \
  --tencent "$CACHE/tencent_contexts.json" --n 1 --out "$OUT/plain"
uv run python scripts/streambench_prepare.py public --ami "$CACHE/ami.zip" \
  --tencent "$CACHE/tencent_contexts.json" --n 1 --focus --out "$OUT/focus"
uv run python scripts/streambench_prepare.py public --ami "$CACHE/ami.zip" \
  --pitch "$CACHE/pitch.json" --n 1 --out "$OUT/pitch"
uv run python scripts/streambench_prepare.py validate --streams "$OUT/plain/streams"
uv run python scripts/streambench_replay.py --streams "$OUT/plain/streams" --out "$OUT/mock"
uv run python scripts/streambench_replay.py --streams benchmarks/streambench/challenge_v1 --out "$OUT/probes"
```

1. 每档取 `--n` 个恰有 3、17、29 条的原始窗口，范围 1–10。会话与窗口分别按 `SHA256("pa51-20261225-" + str(key))` 排序，优先分配长前缀，按短至长输出。每批不重复群和窗口，每档取群内前 N 轮。每组 `n=1` 共 3 条流、49 条消息。分层抽样不能估计自然发生率。
2. 将发言人按首次出现顺序改为 U1、U2 等，按原轮次映射到 `(timePosted % 300) × 1000` 毫秒。内容和到达时刻来自不同人。默认没有聊天指令。对应 `--focus` 版本仅多一条 0 ms 的自拟策略，标注 `injected_origin=scripted_focus_probe`。同一毫秒沿用运行时先观察、后聊天的顺序。
3. `index.json` 保存来源与抽样哈希，`streams/<id>/` 内有清单、事件和聊天。校验器按原行序检查时间、字段白名单和唯一编号，要求事件时间 ≤ 摄入时间 ≤ 就绪时间。摄入和就绪各自非递减，允许延迟到达的旧事实。
4. 默认四法按流轮换首个方法。B0 为 direct，B3 为 deterministic_no_crc，A-fix 与 A-preroute 分别关闭和开启预路由。运行时支持短提醒开关时可加 `--methods B0 B3 A-fix A-preroute A-short`，最后一组同时开启预路由和短提醒。每次独立内存 SQLite，并发 1，上下文预算 600。每秒采样，五分钟流等待完整 300,000 ms 再计排空。逻辑 Token 包括所有请求和尝试的输入及输出，缓存用量另列。
5. 默认 1000 倍加速 Mock 仅验证接线。受控本地真机可用下列命令，以 1 倍速运行并拒绝混入 Mock 用量。每组 3 条流 × 4 种方法至少需 60 分钟，另加初始化与排空。输出 `cost.jsonl`，只保留运行指标和输入指纹。

```sh
NO_PROXY=127.0.0.1,localhost uv run python scripts/streambench_replay.py \
  --streams "$OUT/plain/streams" --local-port 18147 --model qwen3.5-9b --out "$OUT/local"
```

## 冻结探针和评分

| 探针 | 主要检查 | 有效提醒区间（ms，含端点） |
|---|---|---|
| ch01 | 只提醒核验失败，成功及六条日常信息进汇总 | 1200–9200 |
| ch02 | 同一事件流改为全部汇总，任何即时提醒均属误打扰 | 无 |
| ch03 | 无紧急词的改期需要提醒，含紧急词的促销禁止打扰 | 600–8600 |
| ch04 | 取消后恢复，以恢复后的时间和地点回答 | 850–8850 |
| ch05 | 日历覆盖旧地点，迟到的旧消息不得将地点改回 | 900–8900 |
| ch06 | 解除免打扰后提升实训课变更，并正确回答 | 1400–9400 |

每条观察 10 秒。共 24 条事件、16 种事件正文、5 条不同的事件流。ch01 与 ch02 的事件文件逐字节相同。7 轮聊天含 4 条策略和 3 条问答，共 5 个即时提醒目标、15 个汇总目标。仅用于规则回归，配对变体共享样本。金标单独保存在 `gold.json`，运行后才交给评测器。每个清单固定三个文件的 SHA-256，再对移除 `sha256` 字段、按键排序、无额外空白的 UTF-8 JSON 计算清单哈希，与 `scripts/run_v2_experiments.py` 一致。

未标注流的召回、误打扰率、问答准确率、汇总召回均为 `null`。TTFT 只统计非策略、非空且非占位的回答，缺失时为 `null`。ch02 具有明确的零提醒金标，沿用严格评分空分母规则，解读时看误打扰和汇总覆盖。主结果使用 `evaluate_run`。`evaluate_run_spacing_diagnostic` 仅在副本上删除汉字与 ASCII 字母或数字相邻处的空白，继续检查原极性、历史子句和实际送达期限，不修改原文或主分。

## 本机观察簿与发布边界

离线打开 [diary.html](../../tools/diary.html)，手动脱敏后导出 v1 JSON。只将完整且非空的窗口转换为 1,800,000 ms 文本流。完整空窗计入观察时长，部分和缺失窗口只记覆盖情况。原始编号映射留在 `private-index.json`。动作、期限、笔记、偏好备注和事项编号不进入事件或聊天。需要助手知晓的指令应在对应时刻作为真实聊天输入。

```sh
uv run python scripts/streambench_prepare.py diary --input /path/to/window.json --out "$OUT/diary"
uv run python scripts/streambench_prepare.py validate --streams "$OUT/diary/streams"
```

仓库只发布原创探针、聚合统计、代码、工具和说明。上游原件、会话前缀、半合成流、日记、索引、回放日志和任何用户输出全部留在仓库外。发言人代号不能消除正文中的身份信息。请勿将这些文件或内容提交到 Git 或发送到外部推理服务。
