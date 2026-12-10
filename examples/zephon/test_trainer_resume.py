# SPDX-License-Identifier: Apache-2.0
"""Probe for the Zephon trainer resume tests in run_training_smoke.sh."""

import argparse
import json
import os
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

FIELDS = ("tokens", "labels", "loss_mask")


def create_tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    fixture = Path(__file__).resolve().parents[2] / "tests/assets/zephon_mixture"
    texts = (
        json.loads(line)["text"]
        for source in ("prose", "code")
        for line in (fixture / source / "data.jsonl").read_text().splitlines()
        if line.strip()
    )
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        texts, trainers.WordLevelTrainer(special_tokens=["<pad>", "<s>", "</s>", "<unk>"])
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(path)


def snapshot(batch):
    """Copy the tiny fixture's model inputs before advancing the iterator."""
    for name in FIELDS:
        value = batch[name]
        if not value.is_cuda or value.shape != (1, 128):
            raise AssertionError(f"Expected CUDA [1, 128] input for {name}")
    return {name: batch[name].detach().cpu() for name in FIELDS}


def record(phase, path, elastic):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import pretrain_gpt as gpt
    import pretrain_gpt_zephon
    from megatron.training import get_train_state
    from megatron.training.datasets.zephon_dataloader import MegatronZephonDataLoader

    world_size = int(os.environ["WORLD_SIZE"])
    expected_world = 2 if elastic and phase == "continuous" else 1
    if world_size != expected_world:
        raise ValueError(f"{phase}: expected {expected_world} DP ranks, got {world_size}")
    local_batches = (8 if elastic else 2) // world_size  # microbatch size 1
    if world_size > 1:
        path = path.with_stem(f"{path.stem}-rank{os.environ['RANK']}")
    consumed, discarded, restores = [], [], []
    restore = MegatronZephonDataLoader.restore_state
    get_batch = gpt.get_batch
    forward = gpt.GPTModel.forward

    @wraps(restore)
    def observe_restore(loader, state):
        result = restore(loader, state)
        restores.append(get_train_state().iteration)
        return result

    @wraps(get_batch)
    def read_batch(*args, **kwargs):
        if phase == "shifted" and get_train_state().iteration == 2 and not discarded:
            if restores != [2]:
                raise AssertionError(f"Expected iteration-2 restore before injection: {restores}")
            for _ in range(local_batches):
                values = get_batch(*args, **kwargs)
                discarded.append(snapshot(dict(zip(gpt.BATCH_KEYS, values, strict=True))))
        return get_batch(*args, **kwargs)

    @wraps(forward)
    def observe_forward(model, input_ids, *args, **kwargs):
        if model.training and get_train_state().iteration == 2:
            consumed.append(snapshot({**kwargs, "tokens": input_ids}))
        return forward(model, input_ids, *args, **kwargs)

    with (
        patch.object(MegatronZephonDataLoader, "restore_state", observe_restore),
        patch.object(gpt, "get_batch", read_batch),
        patch.object(gpt.GPTModel, "forward", observe_forward),
    ):
        pretrain_gpt_zephon.main()

    if restores != ([] if phase == "continuous" else [2]):
        raise AssertionError(f"{phase}: unexpected restored iterations {restores}")
    discarded_count = local_batches if phase == "shifted" else 0
    if len(consumed) != local_batches or len(discarded) != discarded_count:
        raise AssertionError(f"{phase}: consumed {len(consumed)}, discarded {len(discarded)}")
    torch.save({"consumed": consumed, "discarded": discarded}, path)


def sequence_key(batch):
    # Sort complete packed sequences. Duplicates retain their multiplicity and field pairing.
    return tuple(tuple(batch[name].flatten().tolist()) for name in FIELDS)


def differences(reference, candidate, *, position):
    result = {}
    for name in FIELDS:
        expected = torch.stack([b[name] for b in reference])
        observed = torch.stack([b[name] for b in candidate])
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise AssertionError(f"{name}: shape or dtype changed")
        indices = (expected != observed).nonzero()
        first = None
        if len(indices):
            m, row, col = indices[0].tolist()
            first = dict(
                index=[row, col],
                expected=expected[m, row, col].item(),
                observed=observed[m, row, col].item(),
            )
            first[position] = m + 1
        result[name] = dict(mismatched_elements=len(indices), first=first)
    return result


def compare(directory, elastic=False):
    traces = {}
    for phase in ("continuous", "resumed", "shifted"):
        paths = (
            ["trace-rank0.pt", "trace-rank1.pt"]
            if elastic and phase == "continuous"
            else ["trace.pt"]
        )
        streams = {"consumed": [], "discarded": []}
        for path in paths:
            shard = torch.load(directory / phase / path, weights_only=True, map_location="cpu")
            for name in streams:
                streams[name].extend(shard[name])
        if len(streams["consumed"]) != (8 if elastic else 2):
            raise AssertionError(f"{phase}: incomplete global batch")
        traces[phase] = streams
    mask_counts = {}
    for phase, trace in traces.items():
        mask = torch.stack([b["loss_mask"] for b in trace["consumed"]])
        zeros, ones = (mask == 0).sum().item(), (mask == 1).sum().item()
        if zeros + ones != mask.numel() or (phase == "continuous" and not (zeros and ones)):
            raise AssertionError(f"{phase}: expected a binary mask and a mixed reference mask")
        mask_counts[phase] = dict(zeros=zeros, ones=ones)
    reference = traces["continuous"]["consumed"]
    candidates = {
        "resumed": traces["resumed"]["consumed"],
        "discarded": traces["shifted"]["discarded"],
        "shifted": traces["shifted"]["consumed"],
    }
    comparisons, missing_sequences = {}, {}
    if elastic:
        reference = sorted(reference, key=sequence_key)
        reference_counts = Counter(map(sequence_key, reference))
    for phase, candidate in candidates.items():
        if elastic:
            candidate = sorted(candidate, key=sequence_key)
            missing_sequences[phase] = (
                reference_counts - Counter(map(sequence_key, candidate))
            ).total()
        comparisons[phase] = differences(
            reference, candidate, position="canonical_sequence" if elastic else "microbatch"
        )
    result = dict(mask_counts=mask_counts, differences=comparisons)
    if elastic:
        result["missing_sequences"] = missing_sequences
    report = json.dumps(result, indent=2)
    (directory / "comparison.json").write_text(report + "\n")
    print(report)
    for phase, fields in comparisons.items():
        for name, result in fields.items():
            if bool(result["mismatched_elements"]) != (phase == "shifted"):
                raise AssertionError(f"Unexpected {phase} comparison for {name}: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--elastic", action="store_true", help="check DP 2-to-1 with global batch size 8"
    )
    parser.add_argument(
        "phase", choices=("continuous", "resumed", "shifted", "compare", "tokenizer")
    )
    parser.add_argument(
        "path", type=Path, help="trace file, comparison directory, or tokenizer output directory"
    )
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.phase == "tokenizer":
        create_tokenizer(args.path)
    elif args.phase == "compare":
        compare(args.path, args.elastic)
    else:
        sys.argv[1:] = args.trainer_args
        record(args.phase, args.path, args.elastic)
