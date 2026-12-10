# Friendly Attacks on Learned-PPR Decoding for Packet-Level Network Coding

Code and results for

> E. Bassak and E. S. Sousa, *"Friendly Attacks on Learned-PPR Decoding for
> Packet-Level Network Coding,"* submitted to IEEE ICASSP 2027.

A learned partial-packet-recovery (PPR) receiver repairs corrupted coded packets
so that they count towards decoding, which shortens the **completion delay** of
rateless network coding. This repository optimises the **transmitter** so that a
**frozen** learned PPR receiver completes faster, without changing the code, the
protocol, the receiver, or the transmit power.

The transmitter scales each of the N coded packets by a learned amplitude
`C·(1+a_i)`, with `C` chosen so that the total frame power is unchanged. The
amplitudes are found offline by a gradient-based *friendly attack*
(Kurmukova & Gündüz, AAAI 2024): an adversarial-style search that **minimises**
the frozen decoder's loss, made differentiable through the hard-decision
pipeline with a straight-through estimator, and averaged over channel noise and
rateless buffer states.

![Mean completion delay vs UEP strength](docs/figures/fig_uep_sweep.png)

## Main results

Released Learned-PPR (Bi-ESANet) checkpoint, K = 8 source packets, N = 15 coded
packets, M = 50 bits per packet. Mean completion delay, lower is better.

**Paper.**

| Setting | Trials | No attack | Friendly attack | Change (95% CI) |
|---|---|---|---|---|
| AWGN, p_r = 0.3 | 30,000 | 3.035 | 2.794 | −0.241 [−0.265, −0.216], −7.9% |
| AWGN, p_r = 0.45 | 30,000 | 4.148 | 3.903 | −0.245 [−0.273, −0.219], −5.9% |
| Rayleigh 15 dB (zero-shot) | 3,000 | 3.189 | 3.118 | −0.071 [−0.106, −0.036] |

**Follow-up experiments for the review (10,000 trials per arm,
[`results/rebuttal_results.csv`](results/rebuttal_results.csv)).**

* The learned amplitudes raise the 8 systematic packets and lower the 7 parity
  packets: a physical-layer **unequal error protection (UEP)** pattern that the
  search finds without being told which packets are systematic (three
  independent searches, two codes).
* Strengthening that pattern (systematic `×(1+δ)`, parity `×(1−δ)`, still
  power-neutral) reduces the mean completion delay by **44.6%** (3.016 → 1.670,
  δ = 0.30) with the learned receiver, and by **49.1%** on a second code with an
  independently trained decoder.
* A classical receiver that only uses error-free packets (CRC-only) gains at
  most 5.7% (δ = 0.05) and is **82% worse with 7.5% completion failures** at
  δ = 0.30. Only the learned decoder can repair the weakened parity packets,
  so it is the learned receiver that makes aggressive UEP pay off.
* The learned profile is worth +0.14 dB of uniform transmit power; δ = 0.30 is
  worth +0.90 dB, at no extra power.

A trial that has not completed within 60 extra packets counts as a failure and is
excluded from `mean_delay`, so that mean is over completed trials only. Where the
failure rate is not negligible the CSV flags it (`mean_is_censored`) and gives
`mean_delay_lower_bound`, which counts each failure at the 60-packet cap. This
matters for the CRC-only receiver at large δ: at δ = 0.40 its `mean_delay` of 2.17
reflects only the 75% of trials that finished, while the lower bound is 16.5.

The full set of tables and figures is in
[`docs/supplementary_rebuttal.pdf`](docs/supplementary_rebuttal.pdf).

## Repository layout

```
friendly/                      the method (our code)
  nc_attack_lib.py             code matrices, induced-BSC channel, differentiable
                               hard-decision pipeline, losses, checkpoint loading
  attack_search.py             friendly-attack search (Algorithm 1)
  eval_completion_delay.py     rateless completion-delay simulator
                               (--attack_npz, --rayleigh, --no_repair, --snr_offset_db)
  train_baseline.py            trains a Learned-PPR (Bi-ESANet) decoder
  make_rebuttal_attacks.py     UEP-rule, random and learned per-packet profiles
  code_quality.py              decoder-free rank-profile score of a coefficient matrix
  plot_cdf.py                  completion-delay CDF from evaluation .npz files
scripts/slurm/                 batch scripts for every experiment
analysis/rebuttal_analysis.py  rebuilds the rebuttal CSV and figures from results/
results/rebuttal/              per-trial completion delays of all 46 rebuttal runs
results/rebuttal_results.csv   one row per run, with confidence intervals
docs/                          supplementary PDF and figures
third_party/                   place the Learned-PPR baseline code here (see below)
```

## Installation

```bash
git clone https://github.com/elahebassak/friendly-attacks-learned-ppr.git
cd friendly-attacks-learned-ppr
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Baseline decoder code (required for training, attack search and
evaluation).** This repository does not redistribute the Learned-PPR baseline
of Shen *et al.* Obtain it from its authors and copy the files listed in
[`third_party/README.md`](third_party/README.md) into `third_party/learned_ppr/`.
The analysis script and the published results do **not** need it.

## Reproducing the results

All scripts are run from the repository root. On a SLURM cluster, pass your
allocation on the command line (`sbatch --account=<acct> ...`); locally, run the
same commands with `bash` and set `SLURM_ARRAY_TASK_ID` for array scripts.

**1. Rebuild every rebuttal table and figure from the published results**
(no GPU, no decoder code):

```bash
python analysis/rebuttal_analysis.py --results results/rebuttal --out analysis_out
```

**2. Train a decoder** (single-stage rateless training, 60 epochs, ~7 h on one
GPU). The seed selects both the coefficient matrix and the training RNG:

```bash
SEED=23 sbatch scripts/slurm/train_baseline.sh       # "code 2" of the rebuttal
```

**3. Friendly-attack search and evaluation** on a trained or released decoder:

```bash
export MODEL=path/to/best_model PMAT=path/to/P_15_8.txt
sbatch scripts/slurm/attack_search.sh                # 2x2 ablation; index 1 = paper champion
sbatch scripts/slurm/eval_completion_delay.sh        # no attack + 4 attacks, 30k trials each
SNR_DB=15 sbatch scripts/slurm/eval_completion_delay.sh   # Rayleigh
```

Use `RAND_MSG=0` (default) to reproduce the paper on the released checkpoint and
`RAND_MSG=1` for independently trained decoders: learned decoders are not
codeword-invariant, so searching on random messages is needed for them.

**4. Rebuttal experiments** (UEP sweep, CRC-only receiver, SNR equivalent,
cross-p_r transfer, second code):

```bash
export MODEL=... PMAT=... MODEL2=... PMAT2=...       # code 1 and code 2 decoders
sbatch scripts/slurm/rebuttal_uep.sh
sbatch scripts/slurm/rebuttal_code2_attack.sh
```

Outputs go to `runs/`. Each evaluation writes an `.npz` with the per-trial
completion delays (`delays`), the number of trials that did not complete within
60 extra packets (`fails`), and the empirical CDF.

## Evaluation protocol

* Completion delay = number of coded packets received beyond the first K until
  the receiver holds K error-free or correctly repaired packets that are linearly
  independent over GF(2) (exact GF(2) rank, `--gf2_rank`).
* Packet loss rate p_r is mapped to a per-bit flip probability
  `p_rb = 1 − (1 − p_r)^(1/M)`, so a packet is error-free with probability
  exactly `1 − p_r`; BPSK over AWGN with `Q(1/σ) = p_rb`.
* Every arm of a comparison uses the same evaluation seed. Mean delays are
  over completed trials; CDFs count failed trials in the denominator.

## Citation

```bibtex
@inproceedings{bassak2027friendly,
  title     = {Friendly Attacks on Learned-{PPR} Decoding for Packet-Level Network Coding},
  author    = {Bassak, Elaheh and Sousa, Elvino Silveira},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2027},
  note      = {Submitted}
}
```

This work builds on:
* H. Shen, Q. T. Sun, Z. Li, H. Qi, Y. Cheng, F. Meng, Y. Wang and Y. Liang,
  "A Learned-PPR decoding scheme for partial packet recovery in network coding,"
  IEEE Internet of Things Journal, vol. 13, no. 10, 2026 (baseline decoder).
* Y. Choukroun and L. Wolf, "Error correction code transformer," NeurIPS 2022.
* A. Kurmukova and D. Gündüz, "Friendly attacks to improve channel coding
  reliability," AAAI 2024.

## License

The code in this repository is released under the [MIT License](LICENSE). The
Learned-PPR baseline in `third_party/` is not part of this repository and keeps
its own license.
