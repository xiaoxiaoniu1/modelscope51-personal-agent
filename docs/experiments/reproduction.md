# 环境配置与完整实验复现指南（macOS & Linux）

本文档提供在干净的 **macOS（Apple Silicon）** 与 **Linux（x86_64 / CUDA GPU 节点）** 环境下复现本项目离线自检、多模态感知、保形风险门控校准以及 `Qwen/Qwen3.5-9B` 真机评测的精确步骤。

> [!IMPORTANT]
> **平台能力边界声明**：
> - **Apple Vision OCR（`scripts/mac_vision_ocr.swift`）仅适用于 macOS**（调用系统原生 `Vision.framework`）。在干净的 Linux 环境中执行 `pip install` **不会**也无法运行 Apple Vision；Linux 环境默认自动回退至跨平台 OCR（`rapidocr-onnxruntime` / `tesseract`）或使用随轨迹缓存的标准感知输出。
> - **离线 `mock` 模式与真实 GPU 模型模式严格隔离**：`uv run pa suite` 默认使用 `src/pa/mock_backend.py` 仅用于零密钥功能冒烟与 CI 回归测试，其模拟耗时与模拟 Token 明确标记为 `usage_source="mock_simulated"`，不可替代真实 `vLLM` 实验结论。

---

## 1. 本次正式实验软硬件环境基线

### 1.1 本地客户端（事件运行时、多模态感知与开环回放驱动）
- **设备**：Apple M5 Mac（16 GB 统一内存，macOS）
- **Python 与包管理**：Python `3.12+`，`uv` 虚拟环境，SQLite `3.x`（WAL 模式，本地磁盘运行目录）
- **本地多模态感知引擎**：
  - 图像感知：Tier-1 SHA-256 像素帧哈希 + Tier-2 macOS `Vision.framework` 原生中文 OCR + Tier-3 低置信度（`< 0.82`）区域 **2.2× Lanczos 局部 ROI 裁剪重验**
  - 语音感知：16kHz 单声道 RMS 静音门控（VAD）+ 本地 `whisper.cpp`（`ggml-base.bin` / `ggml-small.bin`，默认 `WHISPER_INITIAL_PROMPT = ""` 零实体提示词）

### 1.2 远程推理服务端（Slurm GPU 节点）
- **GPU 硬件**：单张 **NVIDIA GeForce RTX 3090（24 GB GDDR6X，可用显存 `23.56 GiB`）** 承载单个推理服务实例
  - *注：节点配备双卡 RTX 3090 时，每张卡独立绑定单个 `vLLM` 实例（`--gres=gpu:1`）以严格复现消费级单卡 24 GB 显存下的低并发物理瓶颈，不使用 `TP=2` 双卡张量并行。*
- **基座模型**：`Qwen/Qwen3.5-9B`（`Qwen3_5ForConditionalGeneration`，混合 Gated-Delta-Net 线性注意力 + 全注意力架构，`bfloat16` 纯语言主干 `--language-model-only` 权重占用 **`16.80 GiB`** 显存）
- **推理引擎**：`vLLM 0.26.0`（CUDA 12.x）
- **关键架构特性**：由于 `Qwen3.5-9B` 含有 Gated-Delta-Net（Mamba 线性状态页），`vLLM 0.26.0` 自动开启实验性 `Mamba cache mode = 'align'` 并将 Prefix Cache 物理页块对齐为 **`528 tokens`**（`attention block size = 528 tokens >= mamba page size`）。短于 `528 tokens` 的请求天然无法凑满单个缓存页；而在跨过 `528 tokens` 页边界的长提示词请求上，服务端引擎日志报告聚合 `Prefix cache hit rate = 20.2%`，但 SSE 流末尾未回填逐请求 `prompt_tokens_details.cached_tokens`（报告中统一标注为 `N/A（SSE 未回填）`）。

---

## 2. 快速安装与离线冒烟验证（macOS & Linux 通用，零 GPU 依赖）

```bash
# 1. 克隆仓库（默认 main 分支对应最新 v2.1-preview；如需切换到冻结的 v2 原始 940 轮基准可 checkout 标签 v2.0-frozen）
git clone https://github.com/xiaoxiaoniu1/modelscope51-personal-agent.git
cd modelscope51-personal-agent

# 2. 创建虚拟环境并安装核心包与测试依赖
uv venv
uv pip install -e ".[dev]"

# 3. 运行全量 195 项自动化单元与回归测试（防泄漏扫描、策略预路由、评分器极性消歧、run_id 隔离、恢复状态机等）
uv run pytest -v

# 4. 运行 10 项离线反例回归门禁
uv run python scripts/verify_counterexamples.py

# 5. 运行独立校准集 (C1-C6, N=216) 保形风险门控阈值校准与各分片抑制率核验
uv run pa calibrate --calibration-root benchmarks/calibration

# 6. 运行离线 Mock 功能冒烟（支持 --policy-prerouting 开启策略预路由对照，仅验证逻辑，不作为性能结论）
uv run pa suite --concurrency 1 --backend mock
uv run pa replay --trace benchmarks/traces/s2_server_3090_urgent_preempt --policy matter --policy-prerouting
```

---

## 3. 多模态媒体生成与真实感知验证

### 3.1 macOS 环境（Apple Vision OCR + `whisper.cpp`）

```bash
# 编译 macOS 原生 Vision OCR 辅助可执行文件（首次运行自动编译或手动预编译）
swiftc -O scripts/mac_vision_ocr.swift -o /tmp/mac_vision_ocr

# 确保已安装 whisper-cli 并配置模型路径（例如 Homebrew 安装的 whisper-cpp）
brew install whisper-cpp
export PA_WHISPER_BIN="$(which whisper-cli)"
export PA_WHISPER_MODEL="/path/to/ggml-small.bin"

# 对盲测场景 S9（门诊截图 + 高铁屏显截图 + 广播语音）执行真实粗细粒度感知检查
uv run pa perceive --trace benchmarks/blind_test/s9_blind_unseen_domains
```

### 3.2 Linux 环境（跨平台 OCR + `whisper.cpp` 或自带感知缓存回放）

干净的 Linux 机器无 `Vision.framework`，可选以下两种路径之一：

```bash
# 路径 A：安装跨平台开源 OCR 与 whisper.cpp 进行本地实时感知
uv pip install rapidocr-onnxruntime
# 编译或安装 whisper.cpp 后导出二进制与权重路径：
export PA_WHISPER_BIN="/path/to/whisper.cpp/build/bin/whisper-cli"
export PA_WHISPER_MODEL="/path/to/ggml-small.bin"
uv run pa perceive --trace benchmarks/blind_test/s9_blind_unseen_domains

# 路径 B：在无音频/OCR 二进制的纯算力节点上，使用轨迹内已固化的确定性感知文本直接评测运行时与大模型调度
# （所有基线 B0/B1/B2/B3/C0/A 共享完全一致的感知输入与耗时记录）
```

---

## 4. 启动 `Qwen/Qwen3.5-9B` 低并发 `vLLM` 服务端

在配备单张 RTX 3090（24 GB）的 Linux GPU 节点（或通过 Slurm 作业节点 `<GPU_HOST>`）启动推理引擎。

### 4.1 物理单槽主实验配置（`--max-num-seqs 1`）

```bash
vllm serve /path/to/Qwen/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 \
  --port 18029 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 \
  --language-model-only \
  --enable-prefix-caching \
  --enforce-eager
```

### 4.2 物理双槽补充对照配置（`--max-num-seqs 2`）

```bash
vllm serve /path/to/Qwen/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 \
  --port 18030 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.90 \
  --language-model-only \
  --enable-prefix-caching \
  --enforce-eager
```

若客户端运行在本地笔记本、服务端运行在远程集群计算节点，可通过 SSH 本地端口转发映射：

```bash
ssh -L 18029:<GPU_COMPUTE_NODE>:18029 <USER>@<GPU_LOGIN_HOST>
```

> [!TIP]
> **NFS 网络文件系统注意事项**：在挂载 NFS 的集群上运行客户端时，请确保 SQLite 状态库写入本地临时目录（如 `/tmp/pa-runtime/`，脚本默认使用独立内存或本地临时库），避免 NFS 文件锁延迟叠加到毫秒级调度测量中。

---

## 5. 复现全部正式实验套件

以下命令将原始逐请求账本、逐事件门控决策、逐事项评分与 2,000 次分层配对 Bootstrap 结果完整落盘至 `artifacts/experiments/<experiment-id>/`：

### 5.1 单槽主实验（`concurrency = 1`，`S1–S12` × 6 基线 × 3 随机种子 = 216 轮）

```bash
uv run python scripts/run_v2_experiments.py \
  --experiment-id qwen35_9b_c1_main_3rep \
  --traces-root benchmarks/traces benchmarks/blind_test \
  --seeds 51 52 53 \
  --repeats 1 \
  --bootstrap 2000 \
  --backend openai \
  --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 \
  --model qwen3.5-9b \
  --speedup 1.0 \
  --concurrency 1 \
  --alpha 0.03 \
  --ablations \
  --stages \
  --stress
```

### 5.2 双槽对照实验（`concurrency = 2`，`S1–S12` × 6 基线 × 3 随机种子 = 216 轮）

```bash
uv run python scripts/run_v2_experiments.py \
  --experiment-id qwen35_9b_c2_dual_slot \
  --traces-root benchmarks/traces benchmarks/blind_test \
  --seeds 51 52 53 \
  --repeats 1 \
  --bootstrap 2000 \
  --backend openai \
  --backend-profile vllm \
  --base-url http://127.0.0.1:18030/v1 \
  --model qwen3.5-9b \
  --speedup 1.0 \
  --concurrency 2 \
  --alpha 0.03 \
  --ablations \
  --stages \
  --stress
```

### 5.3 12 因子单变量消融、抢占阶段微基准与五分钟持续压力实验

```bash
# 12 项单变量消融（在 S1-S12 上逐项隔离单一开关）
uv run python scripts/run_v2_experiments.py \
  --experiment-id qwen35_9b_c1_ablations_cli \
  --traces-root benchmarks/traces benchmarks/blind_test \
  --seeds 51 --repeats 1 --bootstrap 2000 \
  --backend openai --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 --model qwen3.5-9b \
  --speedup 1.0 --concurrency 1 --alpha 0.03 \
  --stages --stress

# 单槽四模式抢占微基准（none / abort_restart / prefix_resume / version_aware_resume）
uv run pa benchmark-preempt \
  --backend openai \
  --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 \
  --model qwen3.5-9b

# 持续五分钟开环高频压力测试（light / near_saturated / overloaded）
uv run python scripts/run_v2_experiments.py \
  --experiment-id qwen35_9b_c1_stress_cli \
  --trace benchmarks/traces/s1_lab_meeting_storm \
  --seeds 51 --repeats 1 --bootstrap 100 \
  --backend openai --backend-profile vllm \
  --base-url http://127.0.0.1:18029/v1 --model qwen3.5-9b \
  --speedup 1.0 --concurrency 1 --alpha 0.03 \
  --ablations --stages \
  --stress smoke_60s light near_saturated overloaded
```

---

## 6. 从原始 JSONL 日志独立重算全部报告数字

所有文档与 `README.md` 中的指标均可直接从 `artifacts/experiments/*/raw_runs.jsonl`、`preemption.jsonl` 与 `stress.jsonl` 无损复算：

```bash
uv run python - <<'PY'
import json
from pathlib import Path

for exp in ("qwen35_9b_c1_main_3rep", "qwen35_9b_c2_dual_slot"):
    p = Path("artifacts/experiments") / exp / "raw_runs.jsonl"
    if not p.exists():
        continue
    rows = [json.loads(line) for line in p.open()]
    b0 = sum(r["total_tokens"] for r in rows if r["variant"] == "direct")
    b2 = sum(r["total_tokens"] for r in rows if r["variant"] == "custom_window")
    ma = sum(r["total_tokens"] for r in rows if r["variant"] == "matter")
    print(f"{exp}: runs={len(rows)} B0={b0} B2={b2} (save={1-b2/b0:.2%}) A={ma} (save={1-ma/b0:.2%})")
PY
```
