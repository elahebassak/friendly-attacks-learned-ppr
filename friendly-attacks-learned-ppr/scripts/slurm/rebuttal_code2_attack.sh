#!/bin/bash
#SBATCH --job-name=lppr-code2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Rebuttal, code 2: friendly-attack search (random-message) on an independently
# trained decoder (train it first: SEED=23 scripts/slurm/train_baseline.sh),
# then a paired 10k-trial evaluation with and without the learned profile.
#   MODEL2=... PMAT2=... sbatch --account=<acct> scripts/slurm/rebuttal_code2_attack.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"          # submit from the repository root
mkdir -p logs
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
M2=${MODEL2:?set MODEL2}; P2=${PMAT2:?set PMAT2}
ATT=runs/rebuttal_code2_attack; OUT=runs/rebuttal; mkdir -p $OUT
python -u friendly/attack_search.py --gpus 0 --model_path "$M2" --P_path "$P2" \
    --code_k 8 --code_n 15 --code_l 50 --p_r 0.3 \
    --form per_packet --loss bce --iters 300 --batch 128 --grad_batches 4 \
    --eval_batch 256 --eval_batches 8 --rand_msg 1 --out $ATT
for tag in base attacked; do
  EXTRA=""; [ $tag = attacked ] && EXTRA="--attack_npz $ATT/attack.npz"
  python -u friendly/eval_completion_delay.py --gpus 0 --model_path "$M2" --P_path "$P2" \
      --code_n 15 --code_k 8 --code_l 50 --p_r 0.3 \
      --trials 10000 --gf2_rank --seed 2 --out $OUT/code2_$tag.npz $EXTRA
done
