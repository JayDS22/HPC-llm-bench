# Runbook (V2)

Copy-paste path from a clean clone to a full set of V2 results. One page.

## Prerequisites

- SSH access to the cluster (`ssh jg@<login-ip>`) with `~/.ssh/<key>` and a matching `~/.ssh/config` `Host nebius` block.
- A read-only Hugging Face token from https://huggingface.co/settings/tokens.
- Optional: W&B API key in `~/.hf_env` as `WANDB_API_KEY=...` (training streams metrics if set; otherwise falls back to `trainer_state.json`).
- Cluster has Pyxis + enroot wired into Slurm (`srun --container-image=docker://...` works).
- Shared scratch path `/mnt/data/$USER` exists and is writable.

## One-time setup

```bash
# 1. Stage secrets in the gitignored .env
cat > .env <<'EOF'
HF_TOKEN=<your-read-token>
HF_HOME=/mnt/data/$USER/hf_cache
HF_HUB_ENABLE_HF_TRANSFER=1
# WANDB_API_KEY=<optional>
# WANDB_PROJECT=hpc-llm-bench-v2
EOF
chmod 600 .env

# 2. Sync .env to the cluster
scp .env nebius:~/.hf_env
ssh nebius 'chmod 600 ~/.hf_env'

# 3. Sync the repo
rsync -av --delete \
  --exclude='.git/' --exclude='.env' --exclude='.env.*' \
  --exclude='results/' --exclude='logs/' \
  ./ nebius:Nebius-Take-Home/

# 4. Pre-stage the base model (saves ~5 min on every later job)
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/prestage_qwen.sbatch'

# 5. Build the SFT dataset (one-shot, ~1 min)
ssh nebius 'srun --partition=earlytalent --qos=gpulimit \
  --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
  --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
  --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
  --container-workdir=/home/jg/Nebius-Take-Home \
  bash -c "set -a; source /home/jg/.hf_env; set +a; \
           pip install --quiet datasets==3.0.2 hf_transfer; \
           python training/data/build_mmlu_sft.py \
             --out /mnt/data/jg/datasets/mmlu_sft.jsonl --n 20000"'
```

## Preflight (every session, before the real jobs)

```bash
ssh nebius 'salloc --partition=earlytalent --qos=gpulimit \
  -N 1 --ntasks-per-node=1 --gres=gpu:2 --cpus-per-task=16 \
  --mem=64G --time=00:15:00 \
  bash -c "cd Nebius-Take-Home && bash scripts/preflight.sh"'
```

Expect "preflight: PASS" within 5 minutes. Fails loud on Pyxis, NCCL, scratch latency, or (when set) W&B.

## Phase 0: validate the cluster (once per session)

```bash
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/validate.sbatch'
# After it finishes (~45 min on 16x H200):
ssh nebius 'cat ~/Nebius-Take-Home/results/validation/<JOB_ID>/report.md'
```

Expect 4 PASS sections (gpu_info, gpu_compute, nccl_bench, hf_smoke) and per-rank NCCL bandwidth numbers from 16 ranks.

## Phase 1: train (16x H200 FSDP)

```bash
# Optional 1-GPU smoke test first (~5 min)
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/train_smoke.sbatch'

# Full multi-node SFT (~2-4 h wall-clock on 16x H200 with FSDP full shard)
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/train.sbatch'

# Consolidate sharded FSDP checkpoint into an HF-loadable directory (~2 min)
ssh nebius 'srun --partition=earlytalent --qos=gpulimit \
  --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:15:00 \
  --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
  --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
  --container-workdir=/home/jg/Nebius-Take-Home \
  bash -c "set -a; source /home/jg/.hf_env; set +a; \
           python training/consolidate_fsdp.py \
             --base-model Qwen/Qwen2.5-7B-Instruct \
             --sharded-dir /mnt/data/jg/checkpoints/qwen25-7b-mmlu-sft/checkpoint-<N>/pytorch_model_fsdp_0 \
             --tokenizer-dir /mnt/data/jg/checkpoints/qwen25-7b-mmlu-sft \
             --out-dir /mnt/data/jg/checkpoints/qwen25-7b-mmlu-sft-merged"'
```

Effective batch at 16 ranks: `per_device(4) * grad_accum(1) * world(16) = 64` samples/step (same as V1).

## Phase 2: evaluate

```bash
# Accuracy: base vs SFT across 6 benchmarks (~2-3 h):
#   MMLU subjects (target + forgetting) + GSM8K + HellaSwag + ARC-Challenge
#   + TruthfulQA + HumanEval (opt out with RUN_HUMANEVAL=0)
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/eval_accuracy.sbatch'

# Throughput: HF + vLLM TP=1/2/4 (~1-2 h, 4 GPUs)
ssh nebius 'cd Nebius-Take-Home && sbatch sbatch/bench_throughput.sbatch'
```

Both fit within the 2-concurrent-job QOS cap; submit together. They use separate `PYTHONUSERBASE` prefixes so parallel pip installs do not step on each other.

## Aggregate

```bash
# Pull JSONs back
rsync -av nebius:Nebius-Take-Home/results/ ./results/

# Produce the 4 V2 summaries (missing fields render as {{MEASURED_IN_RUN}})
python3 scripts/aggregate-results.py \
  --results-dir results \
  --trainer-state /mnt/data/jg/checkpoints/qwen25-7b-mmlu-sft/trainer_state.json \
  --out-dir results
```

Writes:

- `results/throughput-decomposition.md`
- `results/accuracy-delta.md`
- `results/wall-clock.md`
- `results/headline.md`

Plus the existing per-stage files:

- `results/validation/<JOB>/report.md`: cluster validation summary
- `results/eval/accuracy.md`: per-task accuracy table (legacy pairwise)
- `results/eval/throughput.md`: HF vs vLLM-TP=2 (legacy pairwise)

## Generate plots

Needs `matplotlib` + `numpy` locally.

```bash
mkdir -p results/plots
python3 evaluation/plots.py loss --log logs/train-<JOB>.out --out results/plots/loss.png
python3 evaluation/plots.py accuracy --accuracy-json results/eval/accuracy.json --out results/plots/accuracy.png
python3 evaluation/plots.py throughput --hf-json results/eval/throughput_hf.json --vllm-json results/eval/throughput_vllm_tp2.json --out results/plots/throughput.png
```

## Knobs

- Subject of fine-tuning: edit `TARGET` env var when sbatch'ing `eval_accuracy.sbatch`, and rebuild the SFT dataset with a filtered `auxiliary_train` if you want subject-specific gains.
- Eval shots: V2 omits `--num-fewshot` so each task uses its canonical default (MMLU 5, GSM8K 8, HellaSwag 10, ARC 25, HumanEval 0, TruthfulQA 0). Override via `--num-fewshot N` on `eval_mmlu.py` to force a uniform count.
- vLLM perf: `--tensor-parallel-size`, `--max-num-seqs`, and `--kv-cache-dtype fp8` in `evaluation/bench/bench_vllm.py` are the highest-leverage knobs.
- Opt out of HumanEval: `RUN_HUMANEVAL=0 sbatch sbatch/eval_accuracy.sbatch`.

## Pre-commit gate

`.githooks/pre-commit` blocks any commit whose staged diff adds a U+2014 em dash. Activate with `git config core.hooksPath .githooks` (set locally on this clone during V2 prep).
