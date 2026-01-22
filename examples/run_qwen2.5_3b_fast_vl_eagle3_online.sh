#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $SCRIPT_DIR)

NUM_GPUS=${1:-1}

export WANDB_PROJECT="Eagle3-Qwen-VL-Fast"
export WANDB_NAME="Qwen2.5-VL-Fast-3B-$(date +%Y%m%d-%H%M%S)"


torchrun \
    --standalone \
    --nproc_per_node $NUM_GPUS \
    $ROOT_DIR/scripts/train_vla_eagle3.py \
    --base-vlm-target-model /ch/code/spec-vla/pretrained_model/Qwen2.5-VL-3B-Instruct-Action \
    --starvla-checkpoint-name steps_30000_pytorch_model.pt \
    --target-model-path /ch/code/spec-vla/pretrained_model/Qwen2.5-VL-FAST-LIBERO-4in1 \
    --draft-model-config $ROOT_DIR/configs/qwen2-5-vl-fast-3b-eagle3.json \
    --train-data-path $ROOT_DIR/cache/dataset/libero_all_train.jsonl \
    --build-dataset-num-proc 0 \
    --output-dir $ROOT_DIR/outputs/Qwen2.5-VL-3B-FAST-eagle3 \
    --num-epochs 10 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --max-length 2048 \
    --dist-timeout 360 \
    --chat-template qwen2-vl \
    --cache-dir $ROOT_DIR/cache \
    --embedding-key qwen_vl_interface.model.model.language_model.embed_tokens.weight \
    --tp-size 1 \
    --is-vla \
    --action-token-min 151665 \
    --action-token-max 153712 \
    --min-pixels 50176 \
    --max-pixels 802816 \
    --report-to wandb \
    --wandb-name $WANDB_NAME \
    --wandb-project $WANDB_PROJECT
