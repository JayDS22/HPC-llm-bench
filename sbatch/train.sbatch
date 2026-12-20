#!/bin/bash
#SBATCH --job-name=qwen25-7b-mmlu-sft
#SBATCH --partition=earlytalent
#SBATCH --qos=gpulimit
#SBATCH -N 2
#SBATCH --ntasks-per-node=1          # one accelerate-launcher per node
#SBATCH --gres=gpu:8                 # 8 GPUs/node, 16 GPUs total (V2)
#SBATCH --cpus-per-task=112          # 14 CPUs per GPU worker on H200 nodes
#SBATCH --mem=1024G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train-%j.out

set -uo pipefail
mkdir -p logs

# Single-task preinstall into NFS-shared ~/.local. Concurrent pip installs
# from 4 ranks on the same node clobber each other's temp files in the
# container's writable layer; do it once instead.
srun --nodes=1 --ntasks=1 \
     --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/home/jg:/home/jg \
     bash -c '
set -euo pipefail
pip install --user --quiet --no-cache-dir \
    "trl==0.11.4" "accelerate==1.0.1" "transformers==4.46.0" \
    "datasets==3.0.2" "pyyaml" "hf_transfer"
python -c "import trl, accelerate, transformers, datasets; \
  print(\"preinstall OK:\", trl.__version__, accelerate.__version__, \
        transformers.__version__, datasets.__version__)"
'

# Rendezvous coords for accelerate / torch.distributed.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29400

# Main multi-node training.
srun --container-image=docker://nvcr.io/nvidia/pytorch:24.10-py3 \
     --container-mounts=/mnt/data/jg:/mnt/data/jg,/home/jg:/home/jg \
     --container-workdir=/home/jg/Nebius-Take-Home \
     bash -c '
set -euo pipefail
set -a; source /home/jg/.hf_env; set +a

# Surface the --user-installed packages to Python.
export PYTHONPATH=$HOME/.local/lib/python3.10/site-packages:${PYTHONPATH:-}
export PATH=$HOME/.local/bin:$PATH

export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# accelerate launch: --num_processes is TOTAL workers across all machines,
# not per-machine. 2 nodes x 2 GPUs/node = 4 workers total.
# W&B is opt-in: set WANDB_API_KEY in ~/.hf_env to stream metrics; otherwise
# train_sft.py falls back to trainer_state.json which scripts/aggregate-results.py reads.
if [ -n "${WANDB_API_KEY:-}" ]; then
  export WANDB_PROJECT="${WANDB_PROJECT:-hpc-llm-bench-v2}"
  export WANDB_RUN_ID="${WANDB_RUN_ID:-slurm-$SLURM_JOB_ID}"
fi

accelerate launch \
  --config_file training/config/accelerate_fsdp.yaml \
  --num_machines $SLURM_NNODES \
  --num_processes 16 \
  --machine_rank $SLURM_NODEID \
  --main_process_ip $MASTER_ADDR \
  --main_process_port $MASTER_PORT \
  training/train_sft.py --config training/config/sft.yaml
'
