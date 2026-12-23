#!/usr/bin/env bash
#SBATCH --job-name=ms51-pa-vllm
#SBATCH --partition=partition_1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-ms51-pa-%j.out

# ==============================================================================
# ModelScope AIHT2027 5.1 — Slurm 物理锁单槽 / 双槽本地推理服务启动脚本
# 遵守集群存储规范：大容量权重缓存放 ${PA_DATA_ROOT}，SQLite 运行库放 /tmp 本地 SSD
# 自动适配不同计算节点的 NVIDIA 驱动版本（>=580 用 hello_agents/vLLM 0.26，<580 用 afac/vLLM 0.10）
# ==============================================================================
set -euo pipefail

DATA_ROOT="${PA_DATA_ROOT:-/data1/${USER}}"
CONCURRENCY="${PA_CONCURRENCY:-1}"          # 1 = 物理单槽, 2 = 物理双槽
HOST="${PA_HOST:-127.0.0.1}"
PORT="${PA_PORT:-18000}"
GPU_UTIL="${PA_GPU_UTIL:-0.65}"
MODEL_DIR="${PA_MODEL_DIR:-${DATA_ROOT}/model_cache/modelscope/Qwen/Qwen3-4B}"
HELLO_ENV="${DATA_ROOT}/conda_envs/hello_agents"
AFAC_ENV="${DATA_ROOT}/conda_envs/afac"

mkdir -p "${DATA_ROOT}/model_cache/modelscope" "${DATA_ROOT}/slurm_logs" "/tmp/${USER}-pa-runtime"
export TMPDIR="/tmp/${USER}-pa-runtime"

if [ ! -d "$MODEL_DIR" ]; then
  echo "[1/2] Downloading Qwen/Qwen3-4B via ModelScope into ${DATA_ROOT}/model_cache/modelscope ..."
  "$AFAC_ENV/bin/python" -c "
from modelscope import snapshot_download
path = snapshot_download('Qwen/Qwen3-4B', cache_dir='${DATA_ROOT}/model_cache/modelscope')
print('Downloaded to:', path)
"
fi

DRV_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1 || echo 0)"
if [ "${DRV_MAJOR:-0}" -ge 580 ]; then
  ACTIVE_ENV="$HELLO_ENV"
  EXTRA_GUIDED_ARGS=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}')
else
  ACTIVE_ENV="$AFAC_ENV"
  EXTRA_GUIDED_ARGS=(--guided-decoding-backend xgrammar --guided-decoding-disable-any-whitespace)
fi

export PATH="$ACTIVE_ENV/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0

echo "[2/2] Starting vLLM OpenAI server on $(hostname) (driver=${DRV_MAJOR}, env=$(basename "$ACTIVE_ENV")) with --max-num-seqs=${CONCURRENCY} ..."
exec "$ACTIVE_ENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name qwen3-4b \
  --host "$HOST" \
  --port "$PORT" \
  --max-num-seqs "$CONCURRENCY" \
  --max-model-len 4096 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  "${EXTRA_GUIDED_ARGS[@]}" \
  --enforce-eager
