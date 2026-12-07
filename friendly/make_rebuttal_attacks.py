"""
Generate per-packet amplitude profiles as attack.npz files for the ICASSP
rebuttal experiments (reviewer AA6C (i): decoder-aware vs UEP heuristics).

All profiles are per-packet (form='per_packet', param a in R^N) and are
power-normalised by the evaluator exactly like a learned attack, so the
only thing that differs between arms is the SHAPE of the power allocation.

  champ030 / champ045 : the learned champion profiles of the paper
                        (Table A4 / Fig. 4, J_BCE, 3-decimal values)
  sysup_<d>           : systematic-up / parity-down UEP heuristic:
                        systematic packets x(1+d), parity packets x(1-d)
                        d=0.03 matches the champion's sys/parity energy
                        ratio ("matched-energy UEP"); larger d = stronger UEP
  rand_<s>            : random profiles, a ~ N(0, std(a_champ030)), seed s
  flat                : explicit zero profile (= baseline; sanity)
Usage:  python friendly/make_rebuttal_attacks.py  [out_dir]
"""
import os, sys
import numpy as np

K, N = 8, 15
out = sys.argv[1] if len(sys.argv) > 1 else "runs/rebuttal_profiles"
os.makedirs(out, exist_ok=True)

champ030 = np.array([1.003, 1.027, 1.051, 1.026, 1.030, 0.995, 1.040, 1.039,
                     0.992, 1.002, 0.978, 0.975, 0.928, 0.937, 0.970]) - 1.0
champ045 = np.array([0.998, 1.034, 1.092, 1.048, 1.057, 0.994, 1.058, 1.051,
                     0.973, 0.980, 0.949, 0.959, 0.907, 0.931, 0.951]) - 1.0


def save(name, a, note):
    a = np.asarray(a, dtype=np.float32)
    one_plus = 1.0 + a
    C = np.sqrt(N) / np.linalg.norm(one_plus)
    np.savez(os.path.join(out, f"{name}.npz"), param=a, form="per_packet",
             C=float(C), sigma=0.0, note=note)
    print(f"{name:12s} C={C:.4f}  1+a = {np.round(one_plus,3).tolist()}")


save("champ030", champ030, "learned champion J_BCE p_r=0.30 (paper Table A4)")
save("champ045", champ045, "learned champion J_BCE p_r=0.45 (paper Table A4)")
save("flat", np.zeros(N), "zero profile = baseline sanity")

for d in [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]:
    a = np.where(np.arange(N) < K, +d, -d)
    save(f"sysup_{d:.2f}", a, f"UEP heuristic: systematic x(1+{d}), parity x(1-{d})")

sd = float(np.std(champ030))
rng = np.random.default_rng(0)
for s in [1, 2, 3]:
    a = rng.normal(0.0, sd, size=N)
    save(f"rand_{s}", a, f"random profile, std={sd:.4f} matched to champion")

print(f"\nchampion a std = {sd:.4f}; sys/parity mean-amplitude ratio of champ030 = "
      f"{(1+champ030[:K]).mean()/(1+champ030[K:]).mean():.4f}  "
      f"(sysup_0.03 ratio = {1.03/0.97:.4f})")
print("wrote", out)
