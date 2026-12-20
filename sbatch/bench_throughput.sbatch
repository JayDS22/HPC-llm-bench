#!/bin/bash
#SBATCH --job-name=bench-throughput
#SBATCH --partition=earlytalent
#SBATCH --qos=gpulimit
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:30:00
#SBATCH --output=logs/bench-throughput-%j.out

# V2 decomposition: HF baseline + vLLM at TP=1, TP=2, TP=4.
# Target speedup 3.6x = ~1.8x PagedAttention (HF -> vLLM TP=1) x 2.0x TP (TP=1 -> TP=2).
# TP=4 extends the curve.
#
# ponytail: "vLLM-no-paged" is not a vLLM flag; PagedAttention is always on.
# HF generate IS the honest no-paged baseline. Upgrade path if a true toggle
# is needed: patch vllm.worker.model_runner to force a flat KV layout.
#
# HF and vLLM use SEPARATE PYTHONUSERBASE prefixes so vLLM's torch cannot
# ABI-break the HF run's prebuilt flash_attn.
set -uo pipefail
mkdir -p logs results/eval

MODEL="${MODEL:-/mnt/data/jg/checkpoints/qwen25-7b-mmlu-sft-merged}"
PROMPTS=/mnt/data/jg/datasets/bench_prompts.jsonl
OUT_DIR=results/eval
HF_BASE="$HOME/.local/bench-env-hf"
VLLM_BASE="$HOME/.local/bench-env-vllm"

# 1) HF preinstall (clean prefix).
srun --nodes=1 --ntasks=1 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c "
set -uo pipefail
export PYTHONUSERBASE=$HF_BASE
rm -rf $HF_BASE 2>/dev/null || true
mkdir -p $HF_BASE
pip install --user --quiet --no-cache-dir -r requirements/bench-hf.txt
echo 'HF preinstall OK'
"

# 2) Build prompts (idempotent, uses HF env).
srun --nodes=1 --ntasks=1 --gres=gpu:0 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c "
set -euo pipefail
set -a; source /home/jg/.hf_env; set +a
export PYTHONUSERBASE=$HF_BASE
export PYTHONPATH=$HF_BASE/lib/python3.10/site-packages:\${PYTHONPATH:-}
[ -s '$PROMPTS' ] || python evaluation/bench/load_prompts.py \
    --subject high_school_mathematics --n 500 --out '$PROMPTS'
wc -l '$PROMPTS'
"

# 3) HF baseline bench (1 GPU, no paged attention).
srun --nodes=1 --ntasks=1 --gres=gpu:1 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c "
set -euo pipefail
set -a; source /home/jg/.hf_env; set +a
export PYTHONUSERBASE=$HF_BASE
export PYTHONPATH=$HF_BASE/lib/python3.10/site-packages:\${PYTHONPATH:-}
export PATH=$HF_BASE/bin:\$PATH
export PYTHONUNBUFFERED=1
python evaluation/bench/bench_hf.py \
    --model '$MODEL' --prompts '$PROMPTS' --n 500 \
    --batch-size 8 --max-new-tokens 128 \
    --out $OUT_DIR/throughput_hf.json
"

# 4) vLLM preinstall (separate prefix; zstandard upgrade fixes httpx compat).
srun --nodes=1 --ntasks=1 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c "
set -uo pipefail
export PYTHONUSERBASE=$VLLM_BASE
rm -rf $VLLM_BASE 2>/dev/null || true
mkdir -p $VLLM_BASE
pip install --user --quiet --no-cache-dir -r requirements/bench-vllm.txt
echo 'vLLM preinstall OK'
"

# 5) vLLM benches at TP=1, 2, 4. Each srun step claims the GPU slice it needs.
# Sequential (not parallel) so a single model fits in HBM for the TP=1 run.
for TP in 1 2 4; do
  srun --nodes=1 --ntasks=1 --gres=gpu:$TP \
       --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
       --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
       --container-workdir=/home/jg/Nebius-Take-Home \
       bash -c "
set -euo pipefail
set -a; source /home/jg/.hf_env; set +a
export PYTHONUSERBASE=$VLLM_BASE
export PYTHONPATH=$VLLM_BASE/lib/python3.10/site-packages:\${PYTHONPATH:-}
export PATH=$VLLM_BASE/bin:\$PATH
export PYTHONUNBUFFERED=1
python evaluation/bench/bench_vllm.py \
    --model '$MODEL' --prompts '$PROMPTS' --n 500 \
    --tensor-parallel-size $TP --max-num-seqs 256 --max-new-tokens 128 \
    --out $OUT_DIR/throughput_vllm_tp${TP}.json
"
done

# 6) Legacy pairwise HF vs vLLM-TP=2 markdown (kept for the demo slide);
# full 4-mode decomposition is produced by scripts/aggregate-results.py.
srun --nodes=1 --ntasks=1 --gres=gpu:0 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c "
set -euo pipefail
python evaluation/bench/compare_throughput.py \
    --hf   $OUT_DIR/throughput_hf.json \
    --vllm $OUT_DIR/throughput_vllm_tp2.json \
    --out-md $OUT_DIR/throughput.md
cat $OUT_DIR/throughput.md
"
