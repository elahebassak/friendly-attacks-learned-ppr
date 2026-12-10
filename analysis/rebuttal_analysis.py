"""
Reproduce every rebuttal table and figure from the per-trial results.

    python analysis/rebuttal_analysis.py --results results/rebuttal --out analysis_out

Writes
    <out>/rebuttal_results.csv   one row per arm: delays, CDF, failures,
                                 difference vs. its baseline with a 95% bootstrap CI
    <out>/fig_uep_sweep.pdf      mean delay vs UEP strength, both receivers, both codes
    <out>/fig_cdfs.pdf           completion-delay CDFs, learned-PPR vs CRC-only receiver
    <out>/fig_snr_equivalent.pdf learned / UEP profiles vs a uniform power increase
    <out>/fig_profiles.pdf       the learned per-packet profiles
    <out>/fig_buffer_state.pdf   buffer fill N' at completion vs U[K,N]
Only numpy, scipy and matplotlib are needed (no GPU, no decoder code).
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.ticker import MultipleLocator         # noqa: E402
from scipy.stats import norm                          # noqa: E402

K, N, M = 8, 15, 50
MAX_EXTRA = 60          # a trial is a failure if it has not completed by then
BLUE, VERM, GREEN, ORANGE, PURP, SKY, GREY = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "0.45")
DELTAS = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]
DELTAS2 = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LP = "learned friendly-attack profile"
UEP = "UEP: systematic x(1+d), parity x(1-d)"
C1, C2 = "code 1 (released P)", "code 2 (seed-23 P)"
NEU1, NEU2, CRC = ("Learned-PPR, released Bi-ESANet",
                   "Learned-PPR, independently trained Bi-ESANet",
                   "CRC-only (no repair)")

# learned profiles 1+a_i (paper Table A4 and the code-2 search)
CHAMP030 = np.array([1.003, 1.027, 1.051, 1.026, 1.030, 0.995, 1.040, 1.039,
                     0.992, 1.002, 0.978, 0.975, 0.928, 0.937, 0.970])
CHAMP045 = np.array([0.998, 1.034, 1.092, 1.048, 1.057, 0.994, 1.058, 1.051,
                     0.973, 0.980, 0.949, 0.959, 0.907, 0.931, 0.951])
CODE2 = np.array([1.010, 1.010, 1.012, 1.015, 0.999, 1.011, 1.020, 1.014,
                  0.955, 0.981, 0.985, 0.995, 0.996, 0.998, 0.998])


def arms():
    """(arm, experiment, reviewer comment, code, receiver, p_r, profile,
    delta, uniform SNR offset, baseline arm)"""
    g1, r1 = "Decoder-aware vs UEP heuristic", "AA6C-(i), 58C1-1"
    g2 = "Non-neural (CRC-only) receiver"
    g3, r3 = "SNR-equivalent gain", "AA6C-2"
    g4, r4 = "Cross-p_r transfer", "AA6C-3"
    g5 = "Second code + independently trained decoder"
    a = [("base030", g1, r1, C1, NEU1, 0.3, "none (uniform power)", "", "", ""),
         ("champ030", g1, r1, C1, NEU1, 0.3, LP + " (p_r=0.3)", "", "", "base030")]
    a += [(f"sysup_{d:.2f}", g1, r1, C1, NEU1, 0.3, UEP, d, "", "base030") for d in DELTAS]
    a += [(f"rand_{s}", g1, r1, C1, NEU1, 0.3, f"random profile {s} (spread matched)",
           "", "", "base030") for s in (1, 2, 3)]
    a += [("norepair_base", g2, r1, C1, CRC, 0.3, "none (uniform power)", "", "", ""),
          ("norepair_champ", g2, r1, C1, CRC, 0.3, LP + " (p_r=0.3)", "", "", "norepair_base")]
    a += [(f"norepair_sysup_{d:.2f}", g2, r1, C1, CRC, 0.3, UEP, d, "", "norepair_base")
          for d in DELTAS]
    a += [(f"snroff_{o:.2f}", g3, r3, C1, NEU1, 0.3, "uniform power increase (not normalised)",
           "", o, "base030") for o in (0.25, 0.50, 0.75, 1.00, 1.50)]
    a += [("x_base045", g4, r4, C1, NEU1, 0.45, "none (uniform power)", "", "", ""),
          ("x_champ045_at045", g4, r4, C1, NEU1, 0.45, LP + " (p_r=0.45, matched)", "", "", "x_base045"),
          ("x_champ030_at045", g4, r4, C1, NEU1, 0.45, LP + " (p_r=0.3, transferred)", "", "", "x_base045"),
          ("x_champ045_at030", g4, r4, C1, NEU1, 0.3, LP + " (p_r=0.45, transferred)", "", "", "base030")]
    a += [("code2_base", g5, r4, C2, NEU2, 0.3, "none (uniform power)", "", "", ""),
          ("code2_attacked", g5, r4, C2, NEU2, 0.3, LP + " (random-message search)", "", "", "code2_base")]
    a += [(f"code2_sysup_{d:.2f}", g5, r4, C2, NEU2, 0.3, UEP, d, "", "code2_base") for d in DELTAS2]
    a += [("code2_norepair_base", g5, r4, C2, CRC, 0.3, "none (uniform power)", "", "", ""),
          ("code2_norepair_sysup_0.15", g5, r4, C2, CRC, 0.3, UEP, 0.15, "", "code2_norepair_base")]
    return a


class Results:
    def __init__(self, root):
        self.root, self.cache = root, {}

    def __call__(self, name):
        if name not in self.cache:
            d = np.load(os.path.join(self.root, f"{name}.npz"), allow_pickle=True)
            de = np.asarray(d["delays"], float)
            f = int(d["fails"])
            self.cache[name] = dict(d=de, f=f, n=len(de) + f, m=de.mean())
        return self.cache[name]


def boot_ci(a, b, rng, B=10000):
    """95% bootstrap CI of mean(b) - mean(a) (independent resampling; conservative)."""
    da, db = a["d"], b["d"]
    s = [db[rng.integers(0, len(db), len(db))].mean()
         - da[rng.integers(0, len(da), len(da))].mean() for _ in range(B)]
    lo, hi = np.percentile(s, [2.5, 97.5])
    return db.mean() - da.mean(), lo, hi


def write_csv(R, out, rng):
    hdr = ["arm", "experiment", "reviewer_comment", "code", "receiver", "p_r",
           "transmit_profile", "uep_delta", "uniform_snr_offset_db", "trials",
           "completed", "failures", "failure_rate", "mean_delay",
           "mean_is_censored", "mean_delay_lower_bound", "std_delay",
           "median_delay"] + [f"P(D<={t})" for t in range(7)] + [
           "baseline_arm", "diff_vs_baseline", "ci95_low", "ci95_high",
           "relative_change_pct", "significant"]
    rows = []
    for arm, g, rv, code, rec, pr, prof, dlt, off, base in arms():
        r = R(arm)
        frate = r["f"] / r["n"]
        # trials that never completed within MAX_EXTRA extra packets are excluded
        # from mean_delay; counting them at the cap gives a lower bound on the
        # true mean, which matters wherever the failure rate is not negligible.
        lower = (r["d"].sum() + r["f"] * MAX_EXTRA) / r["n"]
        row = [arm, g, rv, code, rec, pr, prof, dlt, off, r["n"], len(r["d"]), r["f"],
               round(frate, 4), round(r["m"], 4),
               "yes" if frate > 0.005 else "no", round(lower, 4),
               round(r["d"].std(ddof=1), 4), float(np.median(r["d"]))]
        row += [round((r["d"] <= t).sum() / r["n"], 4) for t in range(7)]
        if base:
            m, lo, hi = boot_ci(R(base), r, rng)
            row += [base, round(m, 4), round(lo, 4), round(hi, 4),
                    round(100 * m / R(base)["m"], 2), "yes" if (lo > 0 or hi < 0) else "no"]
        else:
            row += [""] * 6
        rows.append(row)
    with open(os.path.join(out, "rebuttal_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)


def style(ax):
    ax.grid(True, color="0.87", lw=0.6)
    ax.set_axisbelow(True)


def fig_uep_sweep(R, out):
    neu = [R("base030")] + [R(f"sysup_{d:.2f}") for d in DELTAS]
    crc = [R("norepair_base")] + [R(f"norepair_sysup_{d:.2f}") for d in DELTAS]
    c2 = [R("code2_base")] + [R(f"code2_sysup_{d:.2f}") for d in DELTAS2]
    d1, d2 = [0] + DELTAS, [0] + DELTAS2
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(d1, [r["m"] for r in neu], color=BLUE, marker="D", ms=5, lw=1.6,
            label="Learned-PPR receiver, code 1 (released)")
    ax.plot(d2, [r["m"] for r in c2], color=BLUE, marker="s", ms=5, lw=1.3, ls="--",
            mfc="white", label="Learned-PPR receiver, code 2 (independently trained)")
    keep = [i for i, r in enumerate(crc) if r["f"] / r["n"] < 0.2]
    ax.plot([d1[i] for i in keep], [crc[i]["m"] for i in keep], color=VERM, marker="o",
            ms=5, lw=1.6, label="CRC-only receiver (no repair), code 1")
    for x, r in zip(d1, crc):
        fr = r["f"] / r["n"]
        if 0.005 < fr < 0.2:
            ax.annotate(f"{100 * fr:.1f}% fail", (x, r["m"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=7.5, color=VERM)
        elif fr >= 0.2:
            ax.annotate(f"{100 * fr:.1f}% fail\n(off scale)", (x, 8.3), fontsize=7.5,
                        color=VERM, ha="center")
    ax.scatter([0.03], [R("champ030")["m"]], marker="*", s=150, color=BLUE, zorder=6,
               label="learned profile (Learned-PPR)")
    ax.scatter([0.03], [R("norepair_champ")["m"]], marker="*", s=150, color=VERM, zorder=6,
               label="learned profile (CRC-only)")
    ax.set_xlabel(r"UEP strength $\delta$ (systematic $\times(1+\delta)$, "
                  r"parity $\times(1-\delta)$, power-normalised)")
    ax.set_ylabel("Mean completion delay")
    ax.set_ylim(1.2, 9.2)
    ax.set_xlim(-0.01, 0.42)
    style(ax)
    ax.legend(fontsize=7.6, loc="upper left", edgecolor="0.5")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_uep_sweep.pdf"))
    plt.close(fig)


def fig_cdfs(R, out):
    def panel(ax, title, items):
        ax.set_xlabel("Completion delay")
        ax.set_ylabel("CDF")
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_title(title, fontsize=10.5)
        style(ax)
        for name, c, mk, lab, ls, fill in items:
            r = R(name)
            xs = np.arange(15)
            y = [(r["d"] <= x).sum() / r["n"] for x in xs]
            fr = r["f"] / r["n"]
            lab = f"{lab} (mean {r['m']:.2f}" + (f", fail {100 * fr:.1f}%)" if r["f"] else ")")
            ax.plot(xs, y, color=c, marker=mk, ms=5, lw=1.4, ls=ls, mec=c,
                    mfc=(c if fill else "white"), label=lab)
        ax.legend(loc="lower right", fontsize=8, edgecolor="0.5")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    panel(axes[0], "(a) Learned-PPR receiver (Bi-ESANet), code 1", [
        ("base030", GREY, "D", "no attack", "-", True),
        ("champ030", BLUE, "o", "learned profile", "-", True),
        ("sysup_0.03", SKY, "^", r"UEP $\delta$=0.03 (matched energy)", "--", False),
        ("sysup_0.30", GREEN, "s", r"UEP $\delta$=0.30", "-", True)])
    panel(axes[1], "(b) CRC-only receiver (neural repair disabled), code 1", [
        ("norepair_base", GREY, "D", "no attack", "-", True),
        ("norepair_champ", BLUE, "o", "learned profile", "-", True),
        ("norepair_sysup_0.05", SKY, "^", r"UEP $\delta$=0.05 (CRC optimum)", "--", False),
        ("norepair_sysup_0.30", GREEN, "s", r"UEP $\delta$=0.30", "-", True)])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_cdfs.pdf"))
    plt.close(fig)


def fig_snr_equivalent(R, out):
    offs = [0, 0.25, 0.50, 0.75, 1.00, 1.50]
    om = [R("base030")["m"]] + [R(f"snroff_{o:.2f}")["m"] for o in offs[1:]]
    inv = lambda y: float(np.interp(-y, [-v for v in om], offs))  # noqa: E731
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(offs, om, color=GREY, marker="D", ms=5, lw=1.6,
            label="uniform transmit-power increase (no UEP)")
    eq = {}
    for name, c, lab in [("champ030", BLUE, "learned profile"),
                         ("sysup_0.30", GREEN, r"UEP $\delta$=0.30")]:
        y = R(name)["m"]
        eq[name] = inv(y)
        ax.axhline(y, color=c, ls="--", lw=1)
        ax.plot([eq[name]], [y], marker="o", color=c, ms=7)
        ax.annotate(f"{lab}: {y:.3f}\n$\\equiv$ +{eq[name]:.2f} dB", (eq[name], y),
                    xytext=(8, 4), textcoords="offset points", fontsize=8.5, color=c)
    ax.set_xlabel("Uniform SNR increase (dB)")
    ax.set_ylabel("Mean completion delay")
    style(ax)
    ax.legend(fontsize=8, loc="upper right", edgecolor="0.5")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_snr_equivalent.pdf"))
    plt.close(fig)
    return eq


def fig_profiles(out):
    nrm = lambda v: v * np.sqrt(N) / np.linalg.norm(v)  # noqa: E731
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    i, w = np.arange(N), 0.27
    for k, (v, c, lab) in enumerate([(CHAMP030, BLUE, "code 1, $p_r$=0.3"),
                                     (CHAMP045, ORANGE, "code 1, $p_r$=0.45"),
                                     (CODE2, PURP, "code 2 (random-message search)")]):
        ax.bar(i + (k - 1) * w, nrm(v) - 1, w, color=c, label=lab)
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(K - 0.5, color=GREY, ls=":", lw=1)
    ax.text((K - 1) / 2, 0.088, "systematic packets", ha="center", fontsize=9, color=GREY)
    ax.text((K + N - 1) / 2, 0.088, "parity packets", ha="center", fontsize=9, color=GREY)
    ax.set_xticks(i)
    ax.set_xlabel("Coded packet index $i$")
    ax.set_ylabel("Normalised amplitude $C(1+a_i)-1$")
    ax.set_ylim(-0.11, 0.105)
    ax.grid(True, axis="y", color="0.87", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="lower left", edgecolor="0.5")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_profiles.pdf"))
    plt.close(fig)


def fig_buffer_state(R, out):
    c = np.minimum(K + R("base030")["d"], N + 1)
    vals = np.arange(K, N + 2)
    p = np.array([(c == v).mean() for v in vals])
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.bar(np.arange(len(vals)), p, color=BLUE, label="empirical (no attack)")
    ax.hlines(1 / (N - K + 1), -0.5, len(vals) - 1.5, color=VERM, lw=1.8,
              label=r"$\mathcal{U}[K,N]$ (Algorithm 1)")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels([str(v) for v in vals[:-1]] + [">N"])
    ax.set_xlabel(r"Buffer fill $N'$ at which the receiver completes")
    ax.set_ylabel("Probability")
    ax.grid(True, axis="y", color="0.87", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, edgecolor="0.5")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_buffer_state.pdf"))
    plt.close(fig)
    return float(p[2:5].sum())


def induced_loss_table():
    """Per-packet loss under Eq. (1) for the UEP rule (p_r = 0.3)."""
    p_rb = 1 - (1 - 0.3) ** (1 / M)
    sigma = 1 / norm.isf(p_rb)
    rows = []
    for d in (0, 0.03, 0.10, 0.20, 0.30):
        amp = np.where(np.arange(N) < K, 1 + d, 1 - d)
        C = np.sqrt(N) / np.linalg.norm(amp)
        q = lambda A: 1 - (1 - norm.sf(C * A / sigma)) ** M  # noqa: E731
        rows.append((d, q(1 + d), q(1 - d)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rebuttal")
    ap.add_argument("--out", default="analysis_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.linewidth": 0.8})
    R, rng = Results(args.results), np.random.default_rng(0)
    write_csv(R, args.out, rng)
    fig_uep_sweep(R, args.out)
    fig_cdfs(R, args.out)
    eq = fig_snr_equivalent(R, args.out)
    fig_profiles(args.out)
    mass = fig_buffer_state(R, args.out)
    b = R("base030")["m"]
    print(f"baseline (learned-PPR, code 1): {b:.3f}")
    print(f"learned profile: {R('champ030')['m']:.3f}   UEP d=0.03: {R('sysup_0.03')['m']:.3f}")
    print(f"UEP d=0.30: {R('sysup_0.30')['m']:.3f} ({100 * (R('sysup_0.30')['m'] / b - 1):+.1f}%)")
    print(f"CRC-only d=0.30: {R('norepair_sysup_0.30')['m']:.3f} vs {R('norepair_base')['m']:.3f}, "
          f"{R('norepair_sysup_0.30')['f']} failures")
    c2 = R("code2_base")["m"]
    print(f"code 2, UEP d=0.30: {R('code2_sysup_0.30')['m']:.3f} vs {c2:.3f} "
          f"({100 * (R('code2_sysup_0.30')['m'] / c2 - 1):+.1f}%)")
    print(f"SNR-equivalent: learned +{eq['champ030']:.2f} dB, UEP d=0.30 +{eq['sysup_0.30']:.2f} dB")
    print(f"completions at N' in 10..12: {100 * mass:.0f}%")
    print("induced per-packet loss (delta, systematic, parity):")
    for d, s, p in induced_loss_table():
        print(f"  {d:.2f}  {s:.3f}  {p:.3f}")
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
