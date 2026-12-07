#!/bin/bash
#SBATCH --job-name=lppr-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Train a Learned-PPR (Bi-ESANet) decoder, single-stage rateless, 60 epochs.
#   sbatch --account=<acct> scripts/slurm/train_baseline.sh
#   SEED=23 sbatch --account=<acct> scripts/slurm/train_baseline.sh   # "code 2" of the rebuttal
# Env: K N M PR SEED (defaults 8 15 50 0.3 42); P_PATH to fix P instead of drawing it from SEED.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"          # submit from the repository root
mkdir -p logs
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
K=${K:-8}; N=${N:-15}; M=${M:-50}; PR=${PR:-0.3}; SEED=${SEED:-42}
PARG=""; [ -n "${P_PATH:-}" ] && PARG="--P_path $P_PATH"
python -u friendly/train_baseline.py --gpus 0 \
    --code_k $K --code_n $N --code_l $M --p_r $PR --seed $SEED $PARG \
    --stage1_epochs 0 --stage2_epochs 60 \
    --steps_per_epoch 10000 --batch_size 32 --test_len 32000 --workers 4 \
    --out_root runs/train
