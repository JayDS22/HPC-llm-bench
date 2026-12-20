# hpc-llm-bench (V2 design)

Design artifact for scaling the V1 take-home workflow (4 GPUs, 2-way bench, MMLU-only eval) to a V2 target (16x H200, 4-way throughput decomposition, 6-benchmark accuracy suite).

Why this is a design doc and not a results doc: the V1 submission closed out
the Nebius take-home allocation. V2 was scoped and built on the same branch
but never ran on the Nebius hardware. Every quantitative claim below is a
`{{MEASURED_IN_RUN}}` placeholder. `scripts/aggregate-results.py` fills them
in-place against real JSON artefacts from any run on 16x H200 (or proportionally
on a smaller allocation).

The sbatch files, the aggregator, and the preflight work as submitted. The
numbers are the only thing missing, and they fill themselves the moment the
scripts see JSON output.

## What changed in V2

| Axis | V1 | V2 |
| --- | --- | --- |
| Training topology | 2 nodes x 2 GPUs (4 ranks) | 2 nodes x 8 H200 (16 ranks) |
| Effective batch | per_device(4) * grad_accum(4) * world(4) = 64 | per_device(4) * grad_accum(1) * world(16) = 64 |
| Metrics sink | `trainer_state.json` only | W&B when `WANDB_API_KEY` set, else `trainer_state.json` |
| Throughput bench | HF + vLLM TP=2 | HF + vLLM TP=1, TP=2, TP=4 |
| Accuracy suite | MMLU subjects only | MMLU + GSM8K + HellaSwag + ARC-Challenge + TruthfulQA + HumanEval |
| Preflight | none | `scripts/preflight.sh` (Pyxis, NCCL, scratch, W&B) |
| Aggregation | pairwise markdown only | `scripts/aggregate-results.py` emits 4 markdown summaries |
| Pre-commit gate | none | `.githooks/pre-commit` blocks U+2014 em dashes |

## Headline numbers (filled by aggregator when a run exists)

- Accuracy delta on target benchmark (`mmlu_high_school_mathematics`, base -> SFT):
  **{{MEASURED_IN_RUN}} pp**
- Inference throughput speedup (HF -> vLLM TP=2):
  **{{MEASURED_IN_RUN}}**
- Decomposition:
  - HF -> vLLM TP=1 (PagedAttention + continuous batching): {{MEASURED_IN_RUN}}
  - vLLM TP=1 -> TP=2 (tensor parallelism): {{MEASURED_IN_RUN}}
  - HF -> vLLM TP=4 (combined): {{MEASURED_IN_RUN}}
- Training wall-clock on 16x H200 FSDP: **{{MEASURED_IN_RUN}} s** at **{{MEASURED_IN_RUN}} samples/s**.

Target decomposition for the V2 story: `~1.8x paged * ~2.0x TP2 ~= ~3.6x`.

## Architecture (interactive on GitHub)

```mermaid
flowchart LR
    Q[Qwen2.5-7B-Instruct]
    M[cais/mmlu auxiliary_train]
    NGC[NGC PyTorch container]

    P0[Phase 0: cluster validation, 16x H200]
    P1[Phase 1: SFT with FSDP, 2 nodes x 8 H200]
    C[merged checkpoint]
    P2A[Phase 2a: lm-eval across 6 benchmarks]
    P2B[Phase 2b: HF + vLLM TP=1/2/4 throughput]
    AGG[scripts/aggregate-results.py]

    R0[validation report]
    R1[accuracy-delta.md]
    R2[throughput-decomposition.md]
    R3[wall-clock.md]
    R4[headline.md]

    NGC -.-> P0
    NGC -.-> P1
    NGC -.-> P2A
    NGC -.-> P2B

    Q --> P1
    M --> P1
    P1 --> C
    C --> P2A
    C --> P2B
    Q --> P2A

    P0 --> R0
    P2A --> AGG
    P2B --> AGG
    P1 --> AGG
    AGG --> R1
    AGG --> R2
    AGG --> R3
    AGG --> R4
```

## V2 run order (5 steps, when hardware is available)

1. **Preflight**: `scripts/preflight.sh` inside a 2-GPU salloc. Expect PASS within 5 min.
2. **Validate**: `sbatch sbatch/validate.sbatch` across 16 ranks. Expect 4 PASS sections.
3. **Train**: `sbatch sbatch/train.sbatch`. 16x H200 FSDP full fine-tune of Qwen2.5-7B.
4. **Evaluate**: submit `sbatch/eval_accuracy.sbatch` and `sbatch/bench_throughput.sbatch` together.
5. **Aggregate**: `python3 scripts/aggregate-results.py --trainer-state <checkpoint>/trainer_state.json`.

Full copy-paste in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

The whole pipeline assumes Pyxis + accelerate + the `earlytalent` partition
layout from the Nebius V1 take-home. Porting to a different cluster (Zaratan,
a Slurm cluster without Pyxis, a single-node H100 box) requires only the
container-launch steps to change: everything in `training/`, `evaluation/`,
`scripts/`, and the sbatch resource headers is cluster-neutral.

## Reproduction envelope

- Cluster: 2 nodes x 8 H200, Slurm, Pyxis + enroot, partition `earlytalent`, QOS `gpulimit`.
- Container: `nvcr.io/nvidia/pytorch:24.10-py3`.
- No image build step. Dependencies pinned via `pip install --user` into separate `PYTHONUSERBASE` prefixes per workload (`~/.local`, `~/.local/bench-env-hf`, `~/.local/bench-env-vllm`, `~/.local/eval-env`).
- Shared scratch: `/mnt/data/$USER` for HF cache, datasets, checkpoints, bench prompts.

## Promoting to README.md (if V2 ever runs)

Once `scripts/aggregate-results.py` has written real numbers into
`results/headline.md`, `results/throughput-decomposition.md`,
`results/accuracy-delta.md`, and `results/wall-clock.md`:

1. Replace `{{MEASURED_IN_RUN}}` placeholders in this file with the measured values from the aggregator output.
2. `git mv README-V2-DRAFT.md README.md` (overwrites V1).
3. Re-run the em-dash pre-commit gate; any stray em dash blocks the promote.

Until then, `README.md` remains the V1 submission as shipped to Nebius and
this file documents the design that would extend it.
