#!/bin/bash
# Launcher for ROSE training. Edit GPUs / batch size as needed.
# Usage: bash scripts/train_rose.sh
set -e

ROSE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROSE_ROOT"

export PYTHONPATH="$ROSE_ROOT:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false

# Pick GPUs to use, e.g.:
#   GPUS=2          bash scripts/train_rose.sh   # 单卡（卡号2）
#   GPUS=0,1,2,3    bash scripts/train_rose.sh   # 多卡
#   不设置则默认占用全部可见显卡
GPUS=${GPUS:-}
if [ -n "$GPUS" ]; then
    export CUDA_VISIBLE_DEVICES=$GPUS
    NUM_GPUS=$(echo "$GPUS" | awk -F',' '{print NF}')
else
    NUM_GPUS=${NUM_GPUS:-8}
fi
echo "[train_rose] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}  NUM_GPUS=${NUM_GPUS}"

MAIN_PORT=${MAIN_PORT:-29500}
CONFIG=${CONFIG:-configs/train_rose.yaml}

LAUNCH_ARGS=(
    --num_processes ${NUM_GPUS}
    --num_machines 1
    --mixed_precision bf16
    --main_process_port ${MAIN_PORT}
)
# 单卡时关掉 FSDP，否则会报 world_size=1 的相关错误
if [ "$NUM_GPUS" -gt 1 ]; then
    LAUNCH_ARGS+=(
        --use_fsdp
        --fsdp_sharding_strategy FULL_SHARD
        --fsdp_state_dict_type SHARDED_STATE_DICT
        --fsdp_offload_params false
        --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP
        --fsdp_transformer_layer_cls_to_wrap WanAttentionBlock
    )
fi

accelerate launch "${LAUNCH_ARGS[@]}" \
    train.py \
    --config ${CONFIG}
