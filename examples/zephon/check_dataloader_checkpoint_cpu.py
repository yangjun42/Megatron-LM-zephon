# SPDX-License-Identifier: Apache-2.0
"""Check Megatron's dataloader sidecar save helper with two CPU data ranks."""

import argparse
import json
import secrets
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from megatron.training.checkpointing import maybe_save_dataloader_state


class Lane:
    """Synthetic rank-local stream. The cursor identifies the next record to consume."""

    def __init__(self, rank, seed):
        self.rank = rank
        self.seed = seed
        self.step = 0
        self.cursor = 7 * rank
        self.saves = 0

    def consume(self):
        record = [self.rank, self.seed, self.cursor]
        self.cursor += 1 + (self.cursor + self.rank + self.step) % 4
        self.step += 1
        return record

    def progress(self):
        return dict(rank=self.rank, step=self.step, seed=self.seed, cursor=self.cursor)

    def save_state(self):
        self.saves += 1
        return self.progress()


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def steps(lane, count):
    return [gather(lane.consume()) for _ in range(count)]


class CollectiveLane(Lane):
    is_save_state_rank_independent = True
    is_save_state_collective = True

    def save_state(self):
        return {"lanes": gather(super().save_state())}

    def restore_state(self, payload):
        lanes = payload["lanes"]
        assert [(lane["rank"], lane["step"]) for lane in lanes] == [(0, 2), (1, 2)]
        mine = lanes[self.rank]
        self.seed, self.cursor, self.step = mine["seed"], mine["cursor"], mine["step"]


class RankIndependentLegacy:
    is_save_state_rank_independent = True

    def __init__(self):
        self.saves = 0

    def save_state(self):
        self.saves += 1
        return {"shared_cursor": 2}


def save_case(loader, folder, groups, expected_calls, expected_writes):
    # Forward every write so an accidental overwrite is detectable even with a single file.
    with patch.object(torch, "save", wraps=torch.save) as write:
        maybe_save_dataloader_state(SimpleNamespace(iterable=loader), 2, folder, **groups)
    calls, writes = zip(*gather([loader.saves, write.call_count]))
    assert list(calls) == expected_calls, (calls, expected_calls)
    assert list(writes) == expected_writes, (writes, expected_writes)
    expected_files = [
        f"iter_0000002/mp_rank_00/train_dataloader_dprank{rank:03}.pt"
        for rank, count in enumerate(expected_writes)
        if count
    ]
    files = sorted(str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file())
    assert files == expected_files, (files, expected_files)
    return {"save_calls": calls, "writes": writes, "files": files}


def save_phase(out):
    rank = dist.get_rank()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    singletons = [dist.new_group([r], backend="gloo") for r in range(2)]
    singleton = singletons[rank]
    groups = dict(
        dp_group=dist.group.WORLD, tp_group=singleton, pp_group=singleton, cp_group=singleton
    )

    # The uninterrupted oracle starts from the same private state and never calls the save hook.
    seed = secrets.randbits(61)
    baseline = Lane(rank, seed)
    prefix = steps(baseline, 2)
    boundary = gather(baseline.progress())
    future = steps(baseline, 4)  # Steps 3–5 plus one record for the shifted oracle.

    lane = CollectiveLane(rank, seed)
    assert steps(lane, 2) == prefix
    assert gather(lane.progress()) == boundary
    collective = save_case(lane, out / "collective", groups, [1, 1], [1, 0])
    assert gather(lane.progress()) == boundary, "saving advanced or changed the reader"
    ckpt = out / "collective" / collective["files"][0]
    saved = torch.load(ckpt, weights_only=True)["dataloader_state_dict"]
    assert saved == {"lanes": boundary}, (saved, boundary)

    local = Lane(rank, seed)
    steps(local, 2)
    per_rank = save_case(local, out / "legacy_local", groups, [1, 1], [1, 1])
    local_path = out / "legacy_local" / per_rank["files"][rank]
    assert torch.load(local_path, weights_only=True)["dataloader_state_dict"] == boundary[rank]
    shared = save_case(RankIndependentLegacy(), out / "legacy_shared", groups, [1, 0], [1, 0])
    plain = SimpleNamespace(iterable=iter([10, 20]))
    with patch.object(torch, "save", wraps=torch.save) as write:
        maybe_save_dataloader_state(plain, 2, None, **groups)
    assert not write.called and next(plain.iterable) == 10

    if rank == 0:
        report = dict(
            collective=collective,
            legacy_local=per_rank,
            legacy_shared=shared,
            saved=saved,
            uninterrupted=future[:3],
            next_uninterrupted=future[3],
            plain_disabled_writes=0,
        )
        (out / "save.json").write_text(json.dumps(report, indent=2) + "\n")


def resume_phase(out):
    rank = dist.get_rank()
    previous = json.loads((out / "save.json").read_text())
    reference = previous["uninterrupted"]
    ckpt = out / "collective" / previous["collective"]["files"][0]
    saved = torch.load(ckpt, weights_only=True)["dataloader_state_dict"]

    lane = CollectiveLane(rank, secrets.randbits(61))
    lane.restore_state(saved)
    actual = steps(lane, 3)
    for step, (expected, observed) in enumerate(zip(reference, actual, strict=True), start=3):
        assert observed == expected, (step, expected, observed)

    lane.restore_state(saved)
    if rank == 1:
        assert lane.consume() == reference[0][1]
    shifted = steps(lane, 3)
    following = reference[1:] + [previous["next_uninterrupted"]]
    for step, (expected, after, observed) in enumerate(
        zip(reference, following, shifted, strict=True), start=3
    ):
        assert observed == [expected[0], after[1]] and observed != expected, (step, observed)

    if rank == 0:
        report = dict(
            exact_match=True, restored=actual, shifted=shifted, shifted_mismatch_steps=[3, 4, 5]
        )
        (out / "resume.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Matched uninterrupted steps 3–5; caught a one-record offset on rank 1.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["save", "resume"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("this acceptance test requires assertions; run Python without -O")
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("Launch this test with exactly two CPU data ranks.")
        if args.phase == "save":
            save_phase(args.out)
        else:
            resume_phase(args.out)
    finally:
        dist.destroy_process_group()
