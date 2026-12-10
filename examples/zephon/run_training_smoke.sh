#!/usr/bin/env bash
# Copyright (c) 2026, DatologyAI. All rights reserved.

# End-to-end GPU smoke test: train, checkpoint the model and Zephon stream,
# resume with a configurable GPU count, and complete one additional step.

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
check_gpus=0
case ${1:-} in
    --check-next-batch) check_gpus=1; shift ;;
    --check-elastic-batch) check_gpus=2; shift ;;
esac
dump_folder=${1:-"${repo_root}/outputs/zephon-training-smoke"}
first_phase_gpus=${FIRST_PHASE_GPUS:-2}
second_phase_gpus=${SECOND_PHASE_GPUS:-1}
first_phase_steps=${FIRST_PHASE_STEPS:-2}
total_steps=${TOTAL_STEPS:-3}
canonical_replicas=${CANONICAL_REPLICAS:-2}
run_id=${ZEPHON_RUN_ID:-zephon-training-smoke}
tokenizer_model=${TOKENIZER_MODEL:-EleutherAI/gpt-neox-20b}
python_bin=${PYTHON:-python3}
extra_args=("${@:2}")

if [[ -e "${dump_folder}" ]]; then
    echo "Refusing to reuse existing output: ${dump_folder}" >&2
    echo "Pass a new output path or move the existing directory." >&2
    exit 2
fi

if (( check_gpus )) && [[ $dump_folder != /* ]]; then
    dump_folder="$PWD/$dump_folder"
fi
cd "${repo_root}"

probe=(examples/zephon/test_trainer_resume.py)
global_batch_size=2
if (( check_gpus == 2 )); then
    probe+=(--elastic)
    global_batch_size=8
fi
if (( check_gpus )); then
    total_steps=3
    mkdir -p "$(dirname "$dump_folder")"
    mkdir "$dump_folder"
    if [[ -z ${TOKENIZER_MODEL:-} ]]; then
        tokenizer_model="$dump_folder/tokenizer"
        "$python_bin" "${probe[@]}" tokenizer "$tokenizer_model"
    fi
fi

common_args=(
    --zephon-data-config examples/zephon/elastic_local_jsonl.toml
    --zephon-canonical-replicas "${canonical_replicas}"
    --zephon-run-id "${run_id}"
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "${tokenizer_model}"
    --no-create-attention-mask-in-dataloader
    --num-layers 2
    --hidden-size 128
    --ffn-hidden-size 512
    --num-attention-heads 4
    --seq-length 128
    --max-position-embeddings 128
    --micro-batch-size 1
    --global-batch-size "$global_batch_size"
    --lr 0.0001
    --min-lr 0.00001
    --lr-decay-style cosine
    --lr-decay-iters "${total_steps}"
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.02
    --clip-grad 1.0
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --transformer-impl local
    --no-persist-layer-norm
    --no-gradient-accumulation-fusion
    --no-masked-softmax-fusion
    --no-bias-gelu-fusion
    --no-bias-dropout-fusion
    --bf16
    --eval-iters 0
    --eval-interval 1000
    --log-interval 1
    --save-interval 1
    --ckpt-format torch_dist
)

# Paths are per run so both resume arms can read the same step-2 checkpoint.
train() {
    local gpus=$1 out=$2 phase=$3
    shift 3
    local launcher=(--nproc-per-node "$gpus")
    if (( check_gpus )); then
        launcher+=(--standalone)
    fi
    local entry=(pretrain_gpt_zephon.py)
    if [[ $phase != train ]]; then
        entry=("${probe[@]}" "$phase" "$out/trace.pt")
    fi
    "$python_bin" -m torch.distributed.run "${launcher[@]}" \
        "${entry[@]}" "${common_args[@]}" --dataloader-save "$out/dataloader" --save "$out/model" \
        "${extra_args[@]}" "$@"
}

if (( check_gpus )); then
    fixture_args=(--eod-mask-loss --seed 1234)
    for phase in continuous prefix resumed shifted; do
        out="$dump_folder/$phase"
        mkdir "$out"
        echo "Running $phase phase (${check_gpus} -> 1 GPU resume check)"
        case "$phase" in
            continuous) train "$check_gpus" "$out" continuous "${fixture_args[@]}" --train-iters 3 ;;
            prefix) train "$check_gpus" "$out" train "${fixture_args[@]}" --train-iters 2 ;;
            resumed|shifted)
                cp -R "$dump_folder/prefix/dataloader" "$out/dataloader"
                train 1 "$out" "$phase" "${fixture_args[@]}" --train-iters 3 \
                    --load "$dump_folder/prefix/model" --override-opt-param-scheduler
                ;;
        esac
    done
    "$python_bin" "${probe[@]}" compare "$dump_folder"
    exit
fi

echo "Phase 1: train ${first_phase_steps} steps with ${first_phase_gpus} GPU(s)"
train "$first_phase_gpus" "$dump_folder" train --train-iters "$first_phase_steps"

echo "Phase 2: resume through step ${total_steps} with ${second_phase_gpus} GPU(s)"
train "$second_phase_gpus" "$dump_folder" train --load "${dump_folder}/model" \
    --override-opt-param-scheduler --train-iters "$total_steps"

echo "Zephon training checkpoint/resume smoke test passed: ${dump_folder}"
