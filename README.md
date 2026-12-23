# modelscope51-personal-agent

**面向低并发端侧模型的软硬协同事件调度、保形风险门控与增量状态 Personal Agent 框架（ModelScope AIHT2027 · 课题 5.1）**

面向消费级个人设备与端侧模型的低并发推理约束（`concurrency = 1~2`），构建**模型无关、零外部数据库依赖、可独立 `pip/uv` 安装、对大模型友好（LLM-friendly）**的事件驱动 Personal Agent 运行框架（Harness）与全真三模态回放评测基准。在群聊刷屏、跨模态状态反转（`10:00 → 09:30 → 10:00` / `B12 → C05 → B12`）、真实语音同音噪声与乱序信号涌入时，实现**单槽 `<65 ms` 抢占式实时对话、发送前过期提醒自动撤销与 ≥80% 全链路逻辑 Token 降本**。

---

## 三大核心机制与架构亮点

1. **保形风险控制自适应唤醒门控（`pa.wake_gate` · Split Conformal Risk Control）**
   - 提取 `< 1 ms` 领域无关的 8 维时序实体图特征（词法熵增益、时间/数值密度、否定与撤回极性、活跃事项重合度、告警结构度、感知置信度等），基于有限样本 Split Conformal 分位数校准唤醒阈值 $\hat{\tau}_\alpha$，严格约束关键事件漏唤醒风险 $\mathbb{E}[\text{FNR}] \le \alpha$（默认 $\alpha=0.03$ 下实测 **`100%` 关键召回、零 Token 拦截 `70.7%` 无效唤醒**）；
   - 与单槽实时负载率 $\hat{\rho}_t$ 动态耦合，洪峰期自动将边际非紧急信号滑入延后汇总队列削峰。
2. **单槽 SSE 流式断连硬抢占 + Prefix KV Cache 零浪费断点续生（`pa.model` · Cache-Aware Preemptive Yield & Resume）**
   - 在线拟合设备首字与解码耗时回归模型 $\hat{T}_{\text{est}}(N_{\text{in}}, N_{\text{out}})$，按最小剩余余量（Least-Slack-Time）动态排序前台交互与临期急事；
   - 当 `concurrency = 1` 唯一槽位正被后台长生成占用时，前台 Chat 到达可在单个解码步内主动断开后台 HTTP SSE 流释放 GPU 槽位（RTX 3090 实测前台首字延迟从 **`6,347 ms` 骤降至 `65 ms`，提速 97.6×**）；
   - 待前台排空后，基于 `continue_final_message=true` 携带已生成前缀续写，直接命中引擎 **GPU Prefix KV Cache（实测命中 `320` 个 `cached_tokens`）**，比“断连重算”缩短后台完成耗时 `1,030 ms` 且近乎零额外解码浪费。
3. **Guided-JSON 通用 MVCC 事项状态图、粗细粒度 ROI 回溯与策略 AST 编译（`pa.semantic` / `pa.perception` / `pa.reducer` / `pa.store`）**
   - **粗细粒度多模态感知**：图像侧支持 Tier-1 SHA-256 静止帧 `1 ms` 直跳、Tier-2 Apple Vision 原生 OCR 语义帧差折叠，以及低置信度（`< 0.82`）区域 **2.2× Lanczos 局部 ROI 超分锐化重验**；音频侧集成 RMS VAD 静音门控与 `whisper.cpp` 本地转写；
   - **零关键词硬编码泛化**：采用 Prefix-Pinned 提示布局 + `xgrammar` 有界 JSON Schema 受约束解码输出通用状态图原语（`upsert / revert / cancel`），配合单调 Event-Time 水位线防旧帧回滚、批内因果序折叠（`cancel > revert > upsert`）与 SQLite（WAL）Outbox 发送前 `(matter_rev, policy_rev)` 原子复核，在未见过的 GitHub CI 故障与机场广播语音同音误识（`CA1502 → X1502`）场景下依旧达成 **`100%` 关键召回与 `0` 误打扰**；
   - **Chat 自然语言策略 AST 热更新**：支持用户通过 Chat 自然语言即时定制关注主题、TTL 时限与四级动作路由（`立刻提醒 / 晚点汇总 / 静默记录 / 忽略`），提交新 `policy_rev` 后立即重判在途待发任务。

---

## 真机物理单槽实测摘要（RTX 3090 · `Qwen/Qwen3-4B` · `vLLM --max-num-seqs 1`）

完整分项数据、抢占消融与保形校准曲线详见 [docs/experiments/experiment-log.md](docs/experiments/experiment-log.md)：

- **日常高频多模态主场景（`S1–S4`）**：全链路逻辑 Token 从 `B0`（逐条直推）的 `13,745` 降至 **`2,038`（节省 `85.2%`，扣 Prefix Cache 净省 `87.4%`）**，远超固定时间窗合批基线 `B2`（`61.1%`），关键召回 **`100%`**，误打扰 **`0`**；
- **纳入零预设词跨领域泛化场景（`S1–S4 + S6`）**：全链路逻辑 Token 从 `17,186` 降至 **`3,319`（节省 `80.7%`，扣 Prefix Cache 净省 `82.8%`）**，关键召回 **`100%`**，误打扰 **`0`**；
- **单槽实时对话延迟**：后台长摘要流式解码期间插入用户 Chat，首字延迟从 **`6,347 ms` 降至 `65 ms`（提速 97.6×）**。

---

## 快速开始（零密钥离线自检 & 真实单槽端点评测）

```bash
# 1. 创建虚拟环境并安装独立 CLI 包 (支持 macOS Apple Silicon 与 Linux)
uv venv && uv pip install -e ".[dev]"

# 2. 一键生成 S1~S6 六组全真三模态场景 (.png 窗口截图 + .wav 16kHz 中文语音 + .jsonl 消息流)
uv run python scripts/generate_daily_benchmarks.py

# 3. 查看粗细粒度多模态感知输出 (Apple Vision OCR + 2.2x ROI 超分复核 + whisper.cpp 转写 + 静音/静止帧门控)
uv run pa perceive --trace benchmarks/traces/s6_unseen_domains_ci_and_flight

# 4. 运行保形风险控制 (Split Conformal Risk Control) 唤醒门控校准曲线
uv run pa calibrate

# 5. 运行单槽 (concurrency=1) SSE 流式断连抢占 + Prefix KV Cache 断点续生消融实验
uv run pa benchmark-preempt

# 6. 一键跑完 S1~S6 全场景 B0 (直推) vs B2 (窗口合批) vs A (保形门控+事项图+抢占) 对照矩阵
uv run pa suite --concurrency 1

# 7. 运行全量单元测试 (含真实 OCR + Whisper + 保形校准 + 流式抢占 + 跨领域 Guided-JSON 测试)
uv run pytest

# 8. 接入真实本地或远程单槽 OpenAI 兼容推理引擎 (vLLM --max-num-seqs 1 / PolyStrata / llama-server -np 1)
uv run pa benchmark-preempt --backend openai --base-url http://127.0.0.1:18000/v1 --model qwen3-4b
uv run pa suite \
  --concurrency 1 \
  --backend openai \
  --base-url http://127.0.0.1:18000/v1 \
  --model qwen3-4b \
  --speedup 1.0 \
  --db-path /tmp/pa-runtime/state
```

> **提示（NFS 环境运行注意）**：若在挂载 NFS 网络盘的 Linux GPU 集群节点运行评测，请参考 `scripts/slurm_vllm_single_slot.sh` 将运行时 SQLite WAL 状态库指向本地磁盘路径（如 `/tmp/pa-runtime/state`），避免网络文件系统锁延迟干扰测量。

---

## 目录说明与开源规范

- `docs/proposal/`：[RFC 系统架构与算法设计方案](docs/proposal/proposal.md)
- `docs/experiments/`：[真机单槽与离线回归实验对照台账](docs/experiments/experiment-log.md)
- `src/pa/`：事件协议、粗细粒度多模态感知、保形唤醒门控、MVCC 事项图与 Guided-JSON 归纳器、动态策略 AST、低并发流式抢占网关、SQLite Outbox 存储与 CLI
- `benchmarks/traces/`：`S1~S6` 全真三模态回放轨迹与隔离评分金标
- `scripts/`：多模态基准生成器、macOS 原生 Vision OCR 组件与 Slurm 单槽 `vLLM` 启动脚本
- `tests/`：8 项核心机制与端到端多模态回归测试
- **许可证与隐私边界**：全仓代码与合成回放样本采用 `MIT` 许可证；未脱敏个人采集信号、本地模型权重、运行数据库与密钥配置均由 `.gitignore` 严格隔离。
