#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Alpamayo 2 Edge joint SFT on PAI data (the README "Train jointly" flow).
#
# Usage:
#   PAI_TASK=nav_cot TRAIN_ANNOTATIONS=... VAL_ANNOTATIONS=... ./scripts/train_joint.sh
#   PAI_TASK=trajectory ./scripts/train_joint.sh
#   DRY_RUN=1 ./scripts/train_joint.sh          # print the resolved command, run nothing
#
# Knobs (all optional, env-var overridable):
#   NUM_GPUS PAI_TASK CONFIG_NAME MODEL_DIR PAI_DIR PAI_CLIP_INDEX
#   TRAIN_ANNOTATIONS VAL_ANNOTATIONS RUN_NAME OUTPUT_DIR NUM_WORKERS REPORT_TO
#   OMP_NUM_THREADS MALLOC_ARENA_MAX PROCESS_TITLE
# Extra Hydra overrides may be appended on the command line — they come last,
# so they win over both the config and the values below.

set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$RECIPE_DIR"

# Recipe-local .env (paths, tokens). `set -a` exports them to torchrun; a plain
# `source` would only set shell variables.
set -a
source "$RECIPE_DIR/.env" 2>/dev/null || true
set +a

# Thread and malloc limits must be exported before torchrun: DataLoader workers
# inherit them at fork time, and os.environ changes in Python are too late for
# libraries already initialized in the parent.
#   1. Every library (OMP, MKL, OpenBLAS, PyTorch) defaults to cpu_count
#      threads, so N workers spawn N * cpu_count threads, each with its stack.
#   2. glibc creates 8 * cpu_count malloc arenas per process; freed memory in an
#      arena is never returned to the OS, so RSS/fragmentation grows with the
#      worker count. MALLOC_ARENA_MAX caps that.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

NUM_GPUS=${NUM_GPUS:-8}
PAI_TASK=${PAI_TASK:-nav_cot}
if [[ "$PAI_TASK" == trajectory ]]; then
    TASK_SUFFIX=""
else
    TASK_SUFFIX="_$PAI_TASK"
fi
CONFIG_NAME=${CONFIG_NAME:-sft_joint$TASK_SUFFIX}
MODEL_DIR=${MODEL_DIR:-checkpoints/alpamayo2-edge}
PAI_DIR=${PAI_DIR:-data/pai}
NUM_WORKERS=${NUM_WORKERS:-4}
REPORT_TO=${REPORT_TO:-none}
RUN_NAME=${RUN_NAME:-edge-pai-$PAI_TASK-$(date +%Y%m%d-%H%M%S)}
OUTPUT_DIR=${OUTPUT_DIR:-$RECIPE_DIR/outputs/$RUN_NAME}
# Read by alpamayo.common.process_title; the rank makes workers distinguishable.
export PROCESS_TITLE=${PROCESS_TITLE:-a2e-$PAI_TASK}

[[ -d "$MODEL_DIR" ]] || { echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2; exit 1; }
[[ -d "$PAI_DIR" ]] || { echo "ERROR: PAI_DIR not found: $PAI_DIR" >&2; exit 1; }

# DataLoader tensors cross the worker boundary through /dev/shm.
shm_free_kb=$(df -Pk /dev/shm | awk 'NR == 2 {print $4}')
if [[ -n "${shm_free_kb:-}" ]] && ((shm_free_kb < 4 * 1024 * 1024)); then
    echo "WARNING: /dev/shm has ${shm_free_kb}KB free (<4GB); raise the container's" >&2
    echo "         --shm-size or lower NUM_WORKERS, or workers may die with 'Bus error'." >&2
fi

DATA_ARGS=(
    "data.train_dataset.local_dir=$PAI_DIR"
    "data.val_dataset.local_dir=$PAI_DIR"
)
if [[ "$PAI_TASK" != trajectory ]]; then
    : "${TRAIN_ANNOTATIONS:?set TRAIN_ANNOTATIONS (see README: Navigation and reasoning annotations)}"
    : "${VAL_ANNOTATIONS:?set VAL_ANNOTATIONS (see README: Navigation and reasoning annotations)}"
    DATA_ARGS+=(
        "data.train_dataset.annotations_path=$TRAIN_ANNOTATIONS"
        "data.val_dataset.annotations_path=$VAL_ANNOTATIONS"
        "data.train_dataset.clip_index_metadata=${PAI_CLIP_INDEX:-clip_index.parquet}"
        "data.val_dataset.clip_index_metadata=${PAI_CLIP_INDEX:-clip_index.parquet}"
    )
fi

CMD=(
    torchrun --standalone --nproc_per_node "$NUM_GPUS"
    -m alpamayo2edge_sft.train_hf
    --config-path pkg://alpamayo2edge_sft/configs --config-name "$CONFIG_NAME"
    model.pretrained_model_name_or_path="$MODEL_DIR"
    "${DATA_ARGS[@]}"
    paths.output_dir="$OUTPUT_DIR"
    trainer.dataloader_num_workers="$NUM_WORKERS"
    trainer.report_to="$REPORT_TO"
    trainer.run_name="$RUN_NAME"
    "$@"
)

echo "task=$PAI_TASK config=$CONFIG_NAME gpus=$NUM_GPUS workers=$NUM_WORKERS"
echo "model=$MODEL_DIR data=$PAI_DIR output=$OUTPUT_DIR"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${CMD[@]}"
    echo
    exit 0
fi
"${CMD[@]}"
