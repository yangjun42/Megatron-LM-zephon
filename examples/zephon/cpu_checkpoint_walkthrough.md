# Check dataloader checkpoint coordination on two CPU ranks

A data cursor identifies what a reader will emit next. If two data-parallel
processes (ranks) own different parts of a stream, a checkpoint must preserve
the progress of each reader at the same completed step. In this example both
ranks contribute to a snapshot and rank 0 writes it. The example uses Gloo,
Megatron's `maybe_save_dataloader_state`, and small synthetic readers. Each
step consumes one record per rank.

## Reproduce

From the repository root, use a CPU environment that can import
`megatron.training.checkpointing`. Both launches need access to the same output
directory. Start each launch as a fresh pair of processes.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
out="$(mktemp -d)/run"
probe=examples/zephon/check_dataloader_checkpoint_cpu.py
python -m torch.distributed.run --standalone --nproc-per-node=2 "$probe" save "$out"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$probe" resume "$out"
```

## Read the result

The cursors below are logical record positions in the toy reader. Their
increments vary. A saved cursor points to the next record to consume.

| At the start of | Rank 0 reads | Rank 1 reads |
| --- | ---: | ---: |
| Step 1 | 0 | 7 |
| Step 2 | 1 | 8 |
| Step 3, after restoring the step-2 snapshot | 4 | 11 |

Open `save.json` to see the per-rank write counts and the uninterrupted
reference. Open `resume.json` to compare the next three steps. The test also
restores the same snapshot and deliberately consumes one extra record on rank
1. The first pair delivered in this control is (4, 14), exposing the skipped
record at 11.

| Reader type | Save calls on ranks 0, 1 | File writes on ranks 0, 1 |
| --- | --- | --- |
| Collective save, replicated state | 1, 1 | 1, 0 |
| Legacy per-rank state | 1, 1 | 1, 1 |
| Legacy shared state without a collective | 1, 0 | 1, 0 |

The fixture restores its own cursor from the file produced by the real
Megatron save helper. The single-file check describes this fork's replicated
dataloader sidecar. A distributed checkpoint backend can represent the same
logical snapshot using a different physical layout.
