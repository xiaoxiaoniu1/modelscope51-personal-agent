#!/usr/bin/env bash
#SBATCH --job-name=ms51-pa-9b
#SBATCH --partition=partition_1
#SBATCH --exclude=node3,node4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-ms51-pa-9b-%j.out

set -euo pipefail

DATA_ROOT="${PA_DATA_ROOT:-/data1/${USER}}"
VLLM_ENV="${PA_VLLM_ENV:-${DATA_ROOT}/conda_envs/hello_agents}"
MODEL_DIR="${PA_MODEL_DIR:-${DATA_ROOT}/model_cache/modelscope/Qwen/Qwen3.5-9B}"
export PATH="${VLLM_ENV}/bin:${PATH}"
export TMPDIR="/tmp/${USER}-pa-runtime"
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "${TMPDIR}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  "${PA_MODELSCOPE_PYTHON:-${DATA_ROOT}/conda_envs/afac/bin/python}" - "${MODEL_DIR}" <<'PY'
import sys
from modelscope import snapshot_download

snapshot_download("Qwen/Qwen3.5-9B", local_dir=sys.argv[1])
PY
fi

exec vllm serve "${MODEL_DIR}" \
  --served-model-name "${PA_SERVED_MODEL:-qwen3.5-9b}" \
  --host "${PA_HOST:-127.0.0.1}" \
  --port "${PA_PORT:-18029}" \
  --max-num-seqs "${PA_CONCURRENCY:-1}" \
  --max-model-len "${PA_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${PA_GPU_UTIL:-0.90}" \
  --dtype bfloat16 \
  --language-model-only \
  --enable-prefix-caching \
  --enforce-eager
