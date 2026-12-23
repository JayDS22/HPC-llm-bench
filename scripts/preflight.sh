#!/bin/bash
# V2 preflight. Run from inside an active salloc BEFORE submitting real jobs.
# Checks (fail-loud, under 5 min total):
#   1. Pyxis / enroot works and can pull the NGC container.
#   2. NCCL all-reduce across 2 ranks on 1 node.
#   3. Shared scratch /mnt/data/$USER read/write latency.
#   4. W&B API key validates (optional; warn if unset).
#
# Usage:
#   salloc --partition=earlytalent --qos=gpulimit -N 1 --gres=gpu:2 \
#          --ntasks-per-node=1 --cpus-per-task=16 --mem=64G --time=00:15:00
#   bash scripts/preflight.sh
set -uo pipefail

FAIL=0
step() { echo; echo "=== $1 ==="; }
ok()   { echo "  [ok] $*"; }
warn() { echo "  [warn] $*"; }
err()  { echo "  [FAIL] $*"; FAIL=1; }

IMAGE="docker://nvcr.io/nvidia/pytorch:24.10-py3"
SCRATCH="/mnt/data/${USER:?USER unset}"

step "0. Slurm context"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  err "not inside a Slurm allocation (SLURM_JOB_ID unset). Run inside salloc."
  echo "preflight: ABORT"
  exit 2
fi
ok "SLURM_JOB_ID=$SLURM_JOB_ID  nodes=${SLURM_NNODES:-?}  ntasks=${SLURM_NTASKS:-?}"
ok "partition=${SLURM_JOB_PARTITION:-?}  qos=${SLURM_JOB_QOS:-?}"

step "1. Pyxis container pull + warmup"
t0=$(date +%s)
if timeout 240 srun --ntasks=1 --container-image="$IMAGE" \
                    --container-mounts=/home/${USER}:/home/${USER} \
                    bash -c 'echo container_ok && python -c "import torch; print(\"torch\", torch.__version__)"' \
     > /tmp/preflight-pyxis.log 2>&1; then
  dt=$(( $(date +%s) - t0 ))
  ok "pyxis+pull OK in ${dt}s"
  grep -E '^(container_ok|torch )' /tmp/preflight-pyxis.log | sed 's/^/    /'
else
  err "Pyxis container warmup failed (see /tmp/preflight-pyxis.log)"
  tail -20 /tmp/preflight-pyxis.log | sed 's/^/    /'
fi

step "2. NCCL all-reduce (2 ranks, 1 node)"
# Need 2 GPUs on this allocation. Writes a tiny python script and runs it
# via srun so two ranks talk on NCCL.
NCCL_SCRIPT=/tmp/preflight-nccl.py
cat > "$NCCL_SCRIPT" <<'PY'
import os, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
local = int(os.environ.get("LOCAL_RANK", rank))
torch.cuda.set_device(local)
dist.init_process_group(backend="nccl", init_method="env://")
x = torch.ones(1 << 20, device="cuda") * (rank + 1)
dist.all_reduce(x)
torch.cuda.synchronize()
expected = sum(range(1, world + 1))
got = x[0].item()
assert got == expected, f"all_reduce wrong: got {got} expected {expected}"
if rank == 0:
    print(f"nccl_ok world={world} elems={x.numel()} sum={got}")
dist.destroy_process_group()
PY

if timeout 120 srun --ntasks=2 --ntasks-per-node=2 --gres=gpu:2 \
                    --container-image="$IMAGE" \
                    --container-mounts=/home/${USER}:/home/${USER},/tmp:/tmp \
                    bash -c '
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501
export RANK=$SLURM_PROCID
export WORLD_SIZE=$SLURM_NTASKS
export LOCAL_RANK=$SLURM_LOCALID
python /tmp/preflight-nccl.py
' > /tmp/preflight-nccl.log 2>&1; then
  if grep -q '^nccl_ok ' /tmp/preflight-nccl.log; then
    ok "$(grep '^nccl_ok ' /tmp/preflight-nccl.log)"
  else
    err "NCCL ran but did not print nccl_ok"
    tail -20 /tmp/preflight-nccl.log | sed 's/^/    /'
  fi
else
  err "NCCL all-reduce failed (see /tmp/preflight-nccl.log)"
  tail -20 /tmp/preflight-nccl.log | sed 's/^/    /'
fi

step "3. Shared scratch latency ($SCRATCH)"
if [ ! -d "$SCRATCH" ]; then
  err "$SCRATCH does not exist. Shared scratch not mounted."
else
  TMPF="$SCRATCH/.preflight-$SLURM_JOB_ID"
  # 10 MiB write with fsync, then re-read.
  t0=$(date +%s%N)
  dd if=/dev/urandom of="$TMPF" bs=1M count=10 conv=fsync status=none 2>/dev/null
  w_ms=$(( ($(date +%s%N) - t0) / 1000000 ))
  t0=$(date +%s%N)
  cat "$TMPF" > /dev/null
  r_ms=$(( ($(date +%s%N) - t0) / 1000000 ))
  rm -f "$TMPF"
  if [ "$w_ms" -lt 5000 ] && [ "$r_ms" -lt 5000 ]; then
    ok "10MiB write ${w_ms}ms, read ${r_ms}ms"
  else
    err "shared scratch latency too high (write ${w_ms}ms read ${r_ms}ms, limit 5000ms)"
  fi
fi

step "4. W&B API key"
if [ -z "${WANDB_API_KEY:-}" ]; then
  warn "WANDB_API_KEY unset. Training will fall back to trainer_state.json (OK)."
else
  CODE=$(curl -s -o /tmp/preflight-wandb.json -w '%{http_code}' \
    -X POST -H "Content-Type: application/json" \
    -H "Authorization: Basic $(printf 'api:%s' "$WANDB_API_KEY" | base64)" \
    'https://api.wandb.ai/graphql' \
    -d '{"query":"query{viewer{entity}}"}' 2>/dev/null)
  if [ "$CODE" = "200" ] && grep -q '"entity"' /tmp/preflight-wandb.json 2>/dev/null; then
    ok "WANDB_API_KEY validated (entity=$(python3 -c 'import json,sys; print(json.load(open(\"/tmp/preflight-wandb.json\")).get(\"data\",{}).get(\"viewer\",{}).get(\"entity\",\"?\"))'))"
  else
    err "WANDB_API_KEY did not validate (http=$CODE). Unset it or rotate."
  fi
fi

echo
if [ "$FAIL" -ne 0 ]; then
  echo "preflight: FAIL"
  exit 1
fi
echo "preflight: PASS"
