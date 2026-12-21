#!/usr/bin/env bash
#SBATCH --job-name=ms51-pa-single-slot
#SBATCH --partition=partition_1
#SBATCH --nodelist=node1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=/data1/xli/slurm_logs/ms51-pa-%j.out

# ==============================================================================
# ModelScope AIHT2027 5.1 — Slurm 物理锁单槽 / 双槽本地推理服务启动脚本
# 遵守实验室规范：所有权重缓存放 /data1/xli/model_cache，SQLite 运行库放 /tmp 本地 SSD
# ==============================================================================
set -euo pipefail

CONCURRENCY="${PA_CONCURRENCY:-1}"          # 1 = 物理单槽, 2 = 物理双槽
PORT="${PA_PORT:-18000}"
MODEL_DIR="${PA_MODEL_DIR:-/data1/xli/model_cache/modelscope/Qwen/Qwen3-4B}"
VLLM_ENV="/data1/xli/conda_envs/hello_agents"
MS_ENV="/data1/xli/conda_envs/afac"

mkdir -p /data1/xli/model_cache/modelscope /data1/xli/slurm_logs /tmp/xli-pa-runtime

if [ ! -d "$MODEL_DIR" ]; then
  echo "[1/2] Downloading Qwen/Qwen3-4B via ModelScope into /data1/xli/model_cache/modelscope ..."
  "$MS_ENV/bin/python" -c "
from modelscope import snapshot_download
path = snapshot_download('Qwen/Qwen3-4B', cache_dir='/data1/xli/model_cache/modelscope')
print('Downloaded to:', path)
"
fi

export PATH="$VLLM_ENV/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0

echo "[2/2] Starting vLLM OpenAI server on $(hostname) (RTX 3090) with --max-num-seqs=${CONCURRENCY} ..."
exec "$VLLM_ENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name qwen3-4b \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-num-seqs "$CONCURRENCY" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.45 \
  --enforce-eager
