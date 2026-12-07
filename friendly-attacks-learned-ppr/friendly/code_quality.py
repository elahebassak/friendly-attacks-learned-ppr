"""Decoder-free completion-delay proxy: how fast do CLEAN columns of the
systematic RLNC generator reach GF(2) rank k under random (p_r) erasure.
This isolates CODE quality (independence of received columns) from the
neural repair, so it is a fair way to rank candidate P matrices per shape.
Proxy delay >= real delay (repair only helps), but seed-ranking is valid.

    python friendly/code_quality.py --k 8 --n 15 --p_r 0.3 --seeds 48
prints the proxy score of each candidate seed and the best one; pass that seed
to train_baseline.py (--seed) to train on the selected coefficient matrix."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friendly.nc_attack_lib import load_or_make_P, get_generate_matrix  # noqa: E402

def col_bitmasks(k, n, P):
    G = get_generate_matrix(k, P)          # (k, n), columns are packets
    masks = []
    for j in range(n):
        m = 0
        for i in range(k):
            if G[i, j] & 1:
                m |= (1 << i)
        masks.append(m)
    return masks                            # list of n ints

def gf2_add(basis, v):
    """Try to add vector v (int) to GF(2) basis (list of ints, reduced)."""
    for b in basis:
        v = min(v, v ^ b)
    if v:
        basis.append(v)
        basis.sort(reverse=True)
        return True
    return False

def proxy_delay(k, n, masks, p_r, rng, max_extra=60):
    clean = rng.random(n) >= p_r            # per-column cleanness (0.7 clean)
    basis = []
    # reveal columns 0..n-1 in order; check starting at c=k
    for c in range(1, n + 1):
        j = c - 1
        if clean[j]:
            gf2_add(basis, masks[j])
        if c >= k and len(basis) >= k:
            return c - k
    # extra phase: fresh random columns
    for e in range(1, max_extra + 1):
        c = n + e
        v = int(rng.integers(0, 1 << k))
        if rng.random() >= p_r:
            gf2_add(basis, v)
        if len(basis) >= k:
            return c - k
    return -1

def mean_proxy(k, n, P, p_r=0.3, trials=20000, seed=1):
    rng = np.random.default_rng(seed)
    masks = col_bitmasks(k, n, P)
    ds = [proxy_delay(k, n, masks, p_r, rng) for _ in range(trials)]
    ds = np.array([d for d in ds if d >= 0])
    return ds.mean(), len(ds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--p_r", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=48, help="score seeds 0..seeds-1")
    ap.add_argument("--trials", type=int, default=8000)
    a = ap.parse_args()
    vals = {}
    for s in range(a.seeds):
        P = load_or_make_P(a.k, a.n, None, seed=s)
        vals[s], _ = mean_proxy(a.k, a.n, P, p_r=a.p_r, trials=a.trials, seed=1)
        print(f"seed {s:3d}  proxy delay {vals[s]:.3f}")
    arr = np.array(list(vals.values()))
    best = min(vals, key=vals.get)
    print(f"\nK={a.k} N={a.n} p_r={a.p_r}: best seed {best} ({vals[best]:.3f}); "
          f"median {np.median(arr):.3f}, range {arr.min():.3f}-{arr.max():.3f}")


if __name__ == "__main__":
    main()
