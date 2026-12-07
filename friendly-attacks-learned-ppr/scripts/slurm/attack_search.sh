#!/bin/bash
#SBATCH --job-name=lppr-attack
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Friendly-attack search, 2x2 ablation grid {per_packet, full} x {bce, packet}
# (paper Table 2). Array index 1 (per_packet + bce) is the paper's champion.
#   MODEL=<dir>/best_model PMAT=<dir>/P_15_8.txt sbatch --account=<acct> scripts/slurm/attack_search.sh
# Env: PR (0.3), RAND_MSG (0 = search on the all-zero codeword, as in the paper
# for the released checkpoint; use 1 for independently trained decoders).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"          # submit from the repository root
mkdir -p logs
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
MODEL=${MODEL:?set MODEL=/path/to/best_model}
PMAT=${PMAT:?set PMAT=/path/to/P_15_8.txt}
PR=${PR:-0.3}; RAND_MSG=${RAND_MSG:-0}
FORMS=(per_packet per_packet full full); LOSSES=(packet bce packet bce)
F=${FORMS[$SLURM_ARRAY_TASK_ID]}; L=${LOSSES[$SLURM_ARRAY_TASK_ID]}
python -u friendly/attack_search.py --gpus 0 \
    --model_path "$MODEL" --P_path "$PMAT" \
    --code_k 8 --code_n 15 --code_l 50 --p_r $PR \
    --form $F --loss $L --iters 300 --batch 128 --grad_batches 4 \
    --eval_batch 256 --eval_batches 8 --rand_msg $RAND_MSG \
    --out runs/attack/pr${PR}_${F}_${L}
