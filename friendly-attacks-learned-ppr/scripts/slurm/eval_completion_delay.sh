#!/bin/bash
#SBATCH --job-name=lppr-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Completion-delay evaluation: arm 0 = no attack, arms 1-4 = the attacks of
# attack_search.sh. Same evaluation seed for every arm (paired comparison).
#   MODEL=... PMAT=... sbatch --account=<acct> scripts/slurm/eval_completion_delay.sh
# Env: PR (0.3), TRIALS (30000), SNR_DB (unset = AWGN; set e.g. 15 for Rayleigh).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"          # submit from the repository root
mkdir -p logs
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
MODEL=${MODEL:?set MODEL=/path/to/best_model}
PMAT=${PMAT:?set PMAT=/path/to/P_15_8.txt}
PR=${PR:-0.3}; TRIALS=${TRIALS:-30000}
ARMS=(baseline per_packet_packet per_packet_bce full_packet full_bce)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
EXTRA=""; TAG=awgn
[ "$ARM" != "baseline" ] && EXTRA="--attack_npz runs/attack/pr${PR}_${ARM}/attack.npz"
[ -n "${SNR_DB:-}" ] && EXTRA="$EXTRA --rayleigh --snr_db $SNR_DB" && TAG=ray${SNR_DB}dB
mkdir -p runs/eval
python -u friendly/eval_completion_delay.py --gpus 0 \
    --model_path "$MODEL" --P_path "$PMAT" \
    --code_k 8 --code_n 15 --code_l 50 --p_r $PR \
    --trials $TRIALS --gf2_rank --seed 2 $EXTRA \
    --out runs/eval/pr${PR}_${TAG}_${ARM}.npz
