#!/bin/bash
#SBATCH --job-name=lppr-uep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Rebuttal experiments (results/rebuttal/), 10k trials per arm, eval seed 2.
#   part 0: learned profile vs UEP rule (delta 0.03-0.40) vs random profiles, learned-PPR receiver
#   part 1: CRC-only receiver (--no_repair), same profiles
#   part 2: uniform-power (SNR-equivalent) sweep
#   part 3: cross-p_r transfer of the learned profiles
#   part 4: code 2 (MODEL2/PMAT2): UEP sweep + CRC-only
#   MODEL=... PMAT=... [MODEL2=... PMAT2=...] sbatch --account=<acct> scripts/slurm/rebuttal_uep.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"          # submit from the repository root
mkdir -p logs
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
MODEL=${MODEL:?set MODEL (code 1 decoder)}; PMAT=${PMAT:?set PMAT (code 1 P)}
ATT=runs/rebuttal_profiles; OUT=runs/rebuttal; TRIALS=${TRIALS:-10000}
mkdir -p $OUT
python friendly/make_rebuttal_attacks.py $ATT >/dev/null
ev () {  # ev <tag> <model> <pmat> <p_r> [extra...]
  local tag=$1 m=$2 p=$3 pr=$4; shift 4
  echo "=== $tag ==="
  python -u friendly/eval_completion_delay.py --gpus 0 --model_path "$m" --P_path "$p" \
      --code_n 15 --code_k 8 --code_l 50 --p_r $pr \
      --trials $TRIALS --gf2_rank --seed 2 --out $OUT/$tag.npz "$@"
}
DELTAS="0.03 0.05 0.08 0.10 0.12 0.15 0.20 0.25 0.30 0.40"
case $SLURM_ARRAY_TASK_ID in
0) ev base030 $MODEL $PMAT 0.3
   ev champ030 $MODEL $PMAT 0.3 --attack_npz $ATT/champ030.npz
   for d in $DELTAS; do ev sysup_$d $MODEL $PMAT 0.3 --attack_npz $ATT/sysup_$d.npz; done
   for s in 1 2 3; do ev rand_$s $MODEL $PMAT 0.3 --attack_npz $ATT/rand_$s.npz; done ;;
1) ev norepair_base $MODEL $PMAT 0.3 --no_repair
   ev norepair_champ $MODEL $PMAT 0.3 --no_repair --attack_npz $ATT/champ030.npz
   for d in $DELTAS; do ev norepair_sysup_$d $MODEL $PMAT 0.3 --no_repair --attack_npz $ATT/sysup_$d.npz; done ;;
2) for o in 0.25 0.50 0.75 1.00 1.50; do ev snroff_$o $MODEL $PMAT 0.3 --snr_offset_db $o; done ;;
3) ev x_base045 $MODEL $PMAT 0.45
   ev x_champ045_at045 $MODEL $PMAT 0.45 --attack_npz $ATT/champ045.npz
   ev x_champ030_at045 $MODEL $PMAT 0.45 --attack_npz $ATT/champ030.npz
   ev x_champ045_at030 $MODEL $PMAT 0.3  --attack_npz $ATT/champ045.npz ;;
4) M2=${MODEL2:?set MODEL2 (code 2 decoder)}; P2=${PMAT2:?set PMAT2 (code 2 P)}
   ev code2_base $M2 $P2 0.3
   for d in 0.05 0.10 0.15 0.20 0.25 0.30; do ev code2_sysup_$d $M2 $P2 0.3 --attack_npz $ATT/sysup_$d.npz; done
   ev code2_norepair_base $M2 $P2 0.3 --no_repair
   ev code2_norepair_sysup_0.15 $M2 $P2 0.3 --no_repair --attack_npz $ATT/sysup_0.15.npz ;;
esac
