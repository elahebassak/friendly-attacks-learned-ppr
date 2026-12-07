"""
Completion-delay evaluation, baseline vs friendly-attacked transmission.

Replicates the protocol of the shared test_completion_delay.py exactly
(progressive reveal c = k .. k+max_extra, genie CRC = exact column match,
repaired columns' flips zeroed, last-packet replacement beyond n, real
matrix-rank check), but:

  * all hard-coded paths / probabilities are arguments;
  * the per-position flip probability is the one INDUCED by the attack,
        q_ij = Q( C (1 + A_ij) / sigma ),
    which by the sign-adaptation argument (codeword invariance of the
    induced BSC) is the exact deployment statistic for any message --
    so the receiver-side code below is byte-identical for both arms and
    the only difference is the flip-probability matrix;
  * baseline = no --attack_npz  (then q_ij = p_rb everywhere, matching
    the original script's scalar probability);
  * optional Rayleigh mode: per-position gains r ~ Rayleigh(1/sqrt(2)),
    q_ij = Q( r_ij * C (1 + A_ij) / sigma_snr ), resampled per trial;
  * --gf2_rank: exact rank over GF(2) (recommended; used for all results);
  * --no_repair: CRC-only receiver, neural repair disabled;
  * --snr_offset_db: uniform transmit-power increase (SNR-equivalent sweeps);
  * --receivers R: multicast, the group completes when all R receivers do.

Outputs <out>.npz with the per-trial delays and prints the CDF.
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE = os.path.join(_ROOT, "third_party", "learned_ppr")
sys.path[:0] = [_ROOT, _BASE]
if not os.path.exists(os.path.join(_BASE, "Codes.py")):
    sys.exit("Learned-PPR baseline code not found in third_party/learned_ppr/ "
             "- see third_party/README.md")
from Codes import bin_to_sign, sign_to_bin, full_rank            # noqa: E402
from friendly.nc_attack_lib import (                              # noqa: E402
    load_or_make_P, get_generate_matrix, get_pc_matrix, sigma_from_pr,
    p_rb_from_pr, qfunc, load_attack, amplitude_from_attack,
    torch_load_model)


# ----------------------------------------------------------------------
def build_mats(k, n, P):
    G = torch.tensor(get_generate_matrix(k, P), dtype=torch.long)   # (k, n)
    H = torch.tensor(get_pc_matrix(n - k, P), dtype=torch.long)     # (n, n-k)
    return G, H


def gf2_rank_full(mat):
    """Exact full-rank test over GF(2) (optional strict mode)."""
    a = (np.array(mat) % 2).astype(np.uint8).copy()
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if a[i, c]:
                piv = i
                break
        if piv is None:
            continue
        a[[r, piv]] = a[[piv, r]]
        for i in range(rows):
            if i != r and a[i, c]:
                a[i] ^= a[r]
        r += 1
        if r == rows:
            break
    return r == min(rows, cols)


NO_REPAIR = False   # set by --no_repair: CRC-only receiver, no neural repair


def decode_once(model, device, x, z_pm, H, l, n, n_prime):
    """One neural repair pass; returns (x_pred, true flip bits) as (l,n)."""
    if NO_REPAIR:
        # non-neural receiver: accept only CRC-clean packets, never repair
        y = bin_to_sign(x) * z_pm
        return sign_to_bin(torch.sign(y)).view(l, n).cpu()
    mask = torch.zeros(l, n)
    mask[:, :n_prime] = 1.0
    y = bin_to_sign(x * mask) * z_pm                       # (l, n) +-1
    syndrome = bin_to_sign(
        torch.matmul(sign_to_bin(torch.sign(y)).long(), H) % 2).float()
    mag = y.unsqueeze(0).float()
    syn = syndrome.unsqueeze(0)
    with torch.no_grad():
        z_pred = model(mag.to(device), syn.to(device),
                       mag.transpose(1, 2).to(device),
                       syn.transpose(1, 2).to(device))
    y_flat = y.reshape(1, -1).float().to(device)
    # matches model.loss: x_pred = sign_to_bin(sign(-(-z_pred) * sign(y)))
    x_pred = sign_to_bin(torch.sign(z_pred * torch.sign(y_flat)))
    return x_pred.view(l, n).cpu()


def run_trial(model, device, k, n, l, G, H, P, qmat_fn, rng, max_extra,
              use_gf2):
    """One completion-delay trial; returns delay (>=0) or -1 on failure."""
    m = torch.randint(0, 2, (l, k), generator=None)
    qmat = qmat_fn()                                       # (l, n) flip probs
    z_all = torch.tensor(rng.binomial(1, qmat), dtype=torch.float32)
    extra_cols = []
    G_cur, H_cur, P_cur = G.clone(), H.clone(), P.copy()
    rank_ok = gf2_rank_full if use_gf2 else \
        (lambda M: full_rank(torch.tensor(np.asarray(M, dtype=float))))

    for c in range(k, k + max_extra + 1):
        if c <= n:
            n_prime = c
            mask = torch.zeros(l, n)
            mask[:, :n_prime] = 1.0
            z = bin_to_sign(z_all * mask)
            x = (m @ G_cur) % 2
            x = x * mask
            x_pred = decode_once(model, device, x, z, H_cur, l, n, n_prime)

            flips_np = z_all.numpy()[:, :n_prime]
            clean = (flips_np.sum(axis=0) == 0)            # genie CRC
            match = (x_pred[:, :n_prime].numpy()
                     == x[:, :n_prime].numpy()).all(axis=0)
            good = clean | match
            basis = G_cur[:, :n_prime].numpy()[:, good]
            if extra_cols:
                basis = np.concatenate([basis] + extra_cols, axis=1)
            if basis.shape[1] >= k and rank_ok(basis):
                return c - k
            # accept repaired packets (two-CRC pipeline)
            for j in np.where(match)[0]:
                z_all[:, j] = 0
            if c == n and z_all[:, -1].sum() == 0:
                extra_cols.append(G_cur[:, [-1]].numpy())
        else:
            # replace the last buffered packet with a fresh coded packet
            P_cur = P_cur.copy()
            P_cur[-1, :] = rng.integers(0, 2, (k,))
            G_cur, H_cur = build_mats(k, n, P_cur)
            z_all[:, -1] = torch.tensor(
                rng.binomial(1, qmat[:, -1]), dtype=torch.float32)
            n_prime = n
            mask = torch.ones(l, n)
            z = bin_to_sign(z_all)
            x = (m @ G_cur) % 2
            x_pred = decode_once(model, device, x, z, H_cur, l, n, n_prime)
            flips_np = z_all.numpy()
            clean = (flips_np.sum(axis=0) == 0)
            match = (x_pred.numpy() == x.numpy()).all(axis=0)
            good = clean | match
            basis = G_cur.numpy()[:, good]
            if extra_cols:
                basis = np.concatenate([basis] + extra_cols, axis=1)
            if basis.shape[1] >= k and rank_ok(basis):
                return c - k
            for j in np.where(match)[0]:
                z_all[:, j] = 0
            if z_all[:, -1].sum() == 0:
                extra_cols.append(G_cur[:, [-1]].numpy())
    return -1


def run_trial_multicast(model, device, k, n, l, G, H, P, qmat_fn, rng,
                        max_extra, use_gf2, R):
    """Multicast completion-delay trial with R receivers.

    The SAME coded-packet stream is broadcast to all R receivers (the
    systematic columns, then shared fresh coded columns in the extra
    phase), but each receiver suffers an INDEPENDENT loss/error
    realization. Group completion delay = first c-k at which ALL R
    receivers hold k full-rank repaired packets (i.e. the slowest
    receiver governs). For R=1 this is identical to run_trial."""
    m = torch.randint(0, 2, (l, k), generator=None)
    qmats = [qmat_fn() for _ in range(R)]                  # per-receiver
    z_all = [torch.tensor(rng.binomial(1, qmats[i]), dtype=torch.float32)
             for i in range(R)]
    extra_cols = [[] for _ in range(R)]
    done = [False] * R
    G_cur, H_cur, P_cur = G.clone(), H.clone(), P.copy()
    rank_ok = gf2_rank_full if use_gf2 else \
        (lambda M: full_rank(torch.tensor(np.asarray(M, dtype=float))))

    def receiver_ok(i, n_prime, full):
        """Decode for receiver i at current reveal; True if it now has
        k full-rank good columns. Mutates z_all[i]/extra_cols[i]."""
        mask = torch.ones(l, n) if full else torch.zeros(l, n)
        if not full:
            mask[:, :n_prime] = 1.0
        z = bin_to_sign(z_all[i] * mask) if not full else bin_to_sign(z_all[i])
        x = (m @ G_cur) % 2
        if not full:
            x = x * mask
        x_pred = decode_once(model, device, x, z, H_cur, l, n, n_prime)
        if full:
            flips_np = z_all[i].numpy()
            clean = (flips_np.sum(axis=0) == 0)
            match = (x_pred.numpy() == x.numpy()).all(axis=0)
            good = clean | match
            basis = G_cur.numpy()[:, good]
        else:
            flips_np = z_all[i].numpy()[:, :n_prime]
            clean = (flips_np.sum(axis=0) == 0)
            match = (x_pred[:, :n_prime].numpy()
                     == x[:, :n_prime].numpy()).all(axis=0)
            good = clean | match
            basis = G_cur[:, :n_prime].numpy()[:, good]
        if extra_cols[i]:
            basis = np.concatenate([basis] + extra_cols[i], axis=1)
        if basis.shape[1] >= k and rank_ok(basis):
            return True
        for j in np.where(match)[0]:
            z_all[i][:, j] = 0
        return False

    for c in range(k, k + max_extra + 1):
        if c <= n:
            n_prime = c
            for i in range(R):
                if done[i]:
                    continue
                if receiver_ok(i, n_prime, full=False):
                    done[i] = True
                    continue
                if c == n and z_all[i][:, -1].sum() == 0:
                    extra_cols[i].append(G_cur[:, [-1]].numpy())
        else:
            # one shared fresh coded packet, broadcast to all receivers
            P_cur = P_cur.copy()
            P_cur[-1, :] = rng.integers(0, 2, (k,))
            G_cur, H_cur = build_mats(k, n, P_cur)
            for i in range(R):
                if done[i]:
                    continue
                z_all[i][:, -1] = torch.tensor(
                    rng.binomial(1, qmats[i][:, -1]), dtype=torch.float32)
                if receiver_ok(i, n, full=True):
                    done[i] = True
                    continue
                if z_all[i][:, -1].sum() == 0:
                    extra_cols[i].append(G_cur[:, [-1]].numpy())
        if all(done):
            return c - k
    return -1


# ----------------------------------------------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model = torch_load_model(args.model_path, device)
    model.eval()
    P = load_or_make_P(args.k, args.n, args.P_path, seed=args.code_seed)
    G, H = build_mats(args.k, args.n, P)
    sigma = sigma_from_pr(args.p_r, args.l)
    p_rb = p_rb_from_pr(args.p_r, args.l)

    if args.attack_npz:
        A, form, meta = load_attack(args.attack_npz, args.l, args.n, "cpu")
        g, C = amplitude_from_attack(A)
        logging.info(f"Attack loaded ({form}); C={C:.4f}; "
                     f"mean amp={g.mean():.4f}")
        base_amp = g.numpy()
    else:
        base_amp = np.ones((args.l, args.n))
        logging.info("Baseline run (no attack): unit amplitude")
    off = getattr(args, "snr_offset_db", 0.0)
    if off:
        base_amp = base_amp * (10 ** (off / 20.0))
        logging.info(f"Uniform SNR offset +{off:.3f} dB applied "
                     f"(amplitude x{10**(off/20.0):.4f}, NOT power-normalised)")
    global NO_REPAIR
    NO_REPAIR = bool(getattr(args, "no_repair", False))
    if NO_REPAIR:
        logging.info("NO-REPAIR receiver: CRC-only, neural repair disabled")

    if args.rayleigh:
        snr_lin = 10 ** (args.snr_db / 10.0)
        sig_snr = np.sqrt(1.0 / (2 * snr_lin))

        def qmat_fn():
            r = rng.rayleigh(scale=1 / np.sqrt(2), size=(args.l, args.n))
            x = torch.tensor(r * base_amp / sig_snr)
            return qfunc(x).numpy()
        logging.info(f"Rayleigh mode, SNR={args.snr_db} dB")
    else:
        q_fixed = qfunc(torch.tensor(base_amp / sigma)).numpy()

        def qmat_fn():
            return q_fixed
        logging.info(f"AWGN-BSC mode: target p_rb={p_rb:.4e}, "
                     f"realized mean flip prob={q_fixed.mean():.4e}")

    R = getattr(args, "receivers", 1)
    if R > 1:
        logging.info(f"Multicast mode: R={R} receivers "
                     f"(group completion = slowest receiver)")
    delays, fails = [], 0
    t0 = time.time()
    for t in range(args.trials):
        if R > 1:
            d = run_trial_multicast(model, device, args.k, args.n, args.l,
                                    G, H, P, qmat_fn, rng, args.max_extra,
                                    args.gf2_rank, R)
        else:
            d = run_trial(model, device, args.k, args.n, args.l, G, H, P,
                          qmat_fn, rng, args.max_extra, args.gf2_rank)
        if d < 0:
            fails += 1
        else:
            delays.append(d)
        if (t + 1) % args.log_every == 0:
            arr = np.array(delays)
            logging.info(f"[{t+1}/{args.trials}] mean delay="
                         f"{arr.mean():.3f}  P(D<=4)="
                         f"{(arr <= 4).mean():.3f}  fails={fails}  "
                         f"({time.time()-t0:.0f}s)")

    arr = np.array(delays)
    values, counts = np.unique(arr, return_counts=True)
    cdf = np.cumsum(counts) / args.trials
    logging.info("delay values: " + np.array2string(values))
    logging.info("CDF:          " + np.array2string(cdf, precision=4))
    logging.info(f"mean completion delay = {arr.mean():.4f}  "
                 f"median = {np.median(arr):.1f}  "
                 f"failures(>{args.max_extra}) = {fails}/{args.trials}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, delays=arr, fails=fails, values=values, cdf=cdf,
             p_r=args.p_r, attack=str(args.attack_npz),
             rayleigh=args.rayleigh, snr_db=args.snr_db,
             receivers=getattr(args, "receivers", 1),
             snr_offset_db=getattr(args, "snr_offset_db", 0.0),
             no_repair=bool(getattr(args, "no_repair", False)))
    logging.info(f"Saved {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Completion-delay evaluation")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--P_path", type=str, default=None)
    p.add_argument("--code_seed", type=int, default=42)
    p.add_argument("--code_l", dest="l", type=int, default=50)
    p.add_argument("--code_k", dest="k", type=int, default=8)
    p.add_argument("--code_n", dest="n", type=int, default=14)
    p.add_argument("--p_r", type=float, default=0.3)
    p.add_argument("--attack_npz", type=str, default=None,
                   help="friendly/attack_search.py output; omit for baseline")
    p.add_argument("--receivers", type=int, default=1,
                   help="R multicast receivers; group completes when the "
                        "slowest finishes (R=1 is unicast, the default)")
    p.add_argument("--snr_offset_db", type=float, default=0.0,
                   help="uniform transmit-power increase in dB (for the "
                        "SNR-equivalent-gain sweep); not power-normalised")
    p.add_argument("--no_repair", action="store_true",
                   help="CRC-only non-neural receiver: never repair packets")
    p.add_argument("--rayleigh", action="store_true")
    p.add_argument("--snr_db", type=float, default=15.0)
    p.add_argument("--trials", type=int, default=3000)
    p.add_argument("--max_extra", type=int, default=60)
    p.add_argument("--gf2_rank", action="store_true",
                   help="exact GF(2) rank (default: real rank, as shared code)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gpus", type=str, default="0")
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--out", type=str, default="runs/eval/result.npz")
    args = p.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out + ".log.txt"),
                                  logging.StreamHandler()])
    logging.info(args)
    main(args)
