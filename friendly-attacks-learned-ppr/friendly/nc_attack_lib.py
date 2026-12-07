"""
Shared utilities for the Friendly-Attack + Learned-PPR project.

Conventions (matching the Learned-PPR baseline code, not the paper notation):
    l = packet length in bits  (paper: M)
    k = number of source packets (paper: K)
    n = buffer size / total packets (paper: N)
    Data matrices are (l, n): packets are COLUMNS, bit positions are rows.
    Bits live in {0,1}; the ±1 "sign" domain maps 0 -> +1, 1 -> -1.
    The channel is the multiplicative +-1 BSC induced by hard-decision
    BPSK over AWGN; flip prob p_rb = 1 - (1 - p_r)^(1/l)  (paper Eq. (1)).

The friendly attack inserts a real-valued transmit amplitude beneath this
BSC abstraction:
    amplitude g_ij = C * (1 + A_ij),   C = sqrt(l*n) / ||1 + A||_F
so the frame power budget is met with equality, and the induced flip
probability at position (i,j) becomes  q_ij = Q(g_ij / sigma)  with sigma
calibrated so that the unattacked system (A = 0) reproduces p_rb exactly:
    Q(1/sigma) = p_rb  =>  sigma = 1 / Phi^{-1}(1 - p_rb).
"""
import math
import os
import sys
from statistics import NormalDist

import numpy as np
import torch
import torch.nn.functional as F

# make the repo root importable when running from friendly/
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "third_party", "learned_ppr")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ----------------------------------------------------------------------
# code matrices (identical construction to Main_linear.py)
# ----------------------------------------------------------------------
def get_generate_matrix(k, P_matrix):
    """G^T of shape (k, n): systematic generator, packets as columns."""
    eye = np.eye(k, dtype=np.int8)
    return np.vstack([eye, P_matrix]).T  # (k, n)


def get_pc_matrix(n_minus_k, P_matrix):
    """H of shape (n, n-k): y_bin @ H % 2 gives the (l, n-k) syndrome."""
    eye = np.eye(n_minus_k, dtype=np.int8)
    return np.hstack([P_matrix, eye]).T  # (n, n-k)


def load_or_make_P(k, n, P_path=None, seed=42, save_dir=None):
    """Load a P matrix from file, or generate one from a fixed seed."""
    if P_path is not None and os.path.isfile(P_path):
        P = np.loadtxt(P_path, dtype=np.int8)
        P = np.atleast_2d(P).astype(np.int8)
        assert P.shape == (n - k, k), f"P shape {P.shape} != ({n-k},{k})"
    else:
        rng = np.random.RandomState(seed)
        P = rng.randint(0, 2, (n - k, k)).astype(np.int8)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        np.savetxt(os.path.join(save_dir, f"P_{n}_{k}.txt"), P, fmt="%d")
    return P


def build_code_tensors(k, n, P):
    """torch long tensors: generator (k, n) and pc (n, n-k)."""
    G = torch.tensor(get_generate_matrix(k, P), dtype=torch.long)
    H = torch.tensor(get_pc_matrix(n - k, P), dtype=torch.long)
    return G, H


def pc_supports(H):
    """List over syndrome bits j of the packet-index support of column j."""
    n, nk = H.shape
    return [torch.where(H[:, j] > 0)[0] for j in range(nk)]


# ----------------------------------------------------------------------
# channel calibration
# ----------------------------------------------------------------------
def p_rb_from_pr(p_r, l):
    """Bit-flip probability of the equivalent BSC (paper Eq. (1))."""
    return 1.0 - (1.0 - p_r) ** (1.0 / l)


def sigma_from_pr(p_r, l):
    """AWGN std such that unit-amplitude hard decision flips w.p. p_rb."""
    p_rb = p_rb_from_pr(p_r, l)
    return 1.0 / NormalDist().inv_cdf(1.0 - p_rb)


def qfunc(x):
    """Gaussian tail Q(x) elementwise, numpy or torch."""
    if torch.is_tensor(x):
        return 0.5 * torch.erfc(x / math.sqrt(2.0))
    return 0.5 * math.erfc(x / math.sqrt(2.0)) if np.isscalar(x) \
        else 0.5 * np.vectorize(math.erfc)(np.asarray(x) / math.sqrt(2.0))


# ----------------------------------------------------------------------
# attack parameterization
# ----------------------------------------------------------------------
def expand_attack(param, l, n, form):
    """Return the full (l, n) offset matrix A from the raw parameter."""
    if form == "per_packet":          # param shape (n,)
        return param.unsqueeze(0).expand(l, n)
    elif form == "full":              # param shape (l, n)
        return param
    raise ValueError(form)


def amplitude_from_attack(A):
    """g = C (1 + A) with the exact-power frame normalization C."""
    one_plus = 1.0 + A
    C = math.sqrt(A.numel()) / torch.linalg.norm(one_plus)
    return C * one_plus, C


def flip_prob_matrix(A, sigma):
    """Induced per-position flip probability under the attack (l, n)."""
    g, C = amplitude_from_attack(A)
    return qfunc(g / sigma), C


# ----------------------------------------------------------------------
# differentiable attacked forward pass (optimization only)
# ----------------------------------------------------------------------
def ste_sign(y_phys, tau):
    """Straight-through +-1 bits: forward = sign, backward = d tanh(y/tau)."""
    hard = torch.sign(y_phys)
    hard = torch.where(hard == 0, torch.ones_like(hard), hard)
    soft = torch.tanh(y_phys / tau)
    return hard + (soft - soft.detach())


def soft_syndrome(y_pm, supports):
    """Mod-2 syndrome in the +-1 domain: product over each pc support.

    y_pm: (B, l, n) +-1 (STE) values.  Returns (B, l, n-k) in +-1.
    """
    cols = [torch.prod(y_pm[:, :, idx], dim=-1, keepdim=True) for idx in supports]
    return torch.cat(cols, dim=-1)


def make_suffix_mask(l, n, n_prime, device):
    """(l, n) column mask: first n_prime columns 1, rest 0 (rateless buffer)."""
    m = torch.zeros(l, n, device=device)
    m[:, :n_prime] = 1.0
    return m


def simulate_attacked_batch(param, form, model, supports, sigma, tau,
                            batch, l, n, n_prime, device, hard_eval=False,
                            G=None):
    """Simulate the attacked pipeline for one mask state.

    With G=None the frame carries the all-zero message (s=+1 everywhere).
    With G (a (k, n) generator tensor) random codewords are drawn and the
    error pattern is modulated onto them: by BPSK sign symmetry the flip
    process is message-independent, so this changes nothing physically,
    but the decoder then sees IN-DISTRIBUTION inputs. Empirically the
    learned decoders are NOT codeword-invariant (the all-zero frame is
    far out of distribution), so random-message search is required for
    the found attack to transfer to real traffic.

    Returns dict with z_pred (B, l*n) logits of flips, flips (B, l, n) in
    {0,1}, and colmask (l, n).  With hard_eval=True the graph is detached
    and the exact deployment hard-decision pipeline is used.
    """
    A = expand_attack(param, l, n, form)
    g, C = amplitude_from_attack(A)                      # (l, n)
    colmask = make_suffix_mask(l, n, n_prime, device)    # (l, n)

    w = torch.randn(batch, l, n, device=device) * sigma
    y_phys = g.unsqueeze(0) + w                          # error process

    if hard_eval:
        e_pm = torch.sign(y_phys)
        e_pm = torch.where(e_pm == 0, torch.ones_like(e_pm), e_pm)
    else:
        e_pm = ste_sign(y_phys, tau)

    if G is not None:
        m_msg = torch.randint(0, 2, (batch, l, G.shape[0]), device=device)
        x = torch.matmul(m_msg.float(), G.float().to(device)) % 2
        y_pm = (1.0 - 2.0 * x) * e_pm                    # s * e
    else:
        y_pm = e_pm                                      # all-zero: s=+1

    # untransmitted (masked) packets sit in the buffer as bit 0 -> +1,
    # exactly as in the baseline dataset (bin_to_sign of a zeroed column)
    y_pm = y_pm * colmask.unsqueeze(0) + (1.0 - colmask.unsqueeze(0))

    syndrome = soft_syndrome(y_pm, supports)             # (B, l, n-k) +-1
    magnitude = y_pm

    ctx = torch.no_grad() if hard_eval else torch.enable_grad()
    with ctx:
        z_pred = model(magnitude, syndrome,
                       magnitude.transpose(1, 2), syndrome.transpose(1, 2))

    flips = 0.5 * (1.0 - torch.sign(y_phys.detach()))    # true flip pattern
    flips = flips * colmask.unsqueeze(0)
    return {"z_pred": z_pred, "flips": flips, "colmask": colmask, "C": C}


# ----------------------------------------------------------------------
# attack objectives
# ----------------------------------------------------------------------
def loss_bce(z_pred, flips, colmask, l, n):
    """Bit-level BCE on unmasked positions (baseline objective)."""
    zp = z_pred.view(-1, l, n)
    m = colmask.unsqueeze(0).expand_as(zp)
    return F.binary_cross_entropy_with_logits(
        -zp[m > 0], flips[m > 0])


def loss_packet(z_pred, flips, colmask, l, n, eps=1e-9):
    """Packet-level recovery surrogate (Sec. III-D of the draft).

    Maximizes the expected number of exactly-repaired corrupted packets:
    rho_j = prod_i q_ij with q the per-position probability that the
    decoder's flip decision matches the truth.  Returns -E[#repaired].
    """
    B = z_pred.shape[0]
    p1 = torch.sigmoid(-z_pred).view(B, l, n)            # P(flip = 1)
    q = flips * p1 + (1.0 - flips) * (1.0 - p1)
    logrho = torch.log(q.clamp_min(eps)).sum(dim=1)      # (B, n)
    corrupted = ((flips.sum(dim=1) > 0).float()
                 * colmask[0].unsqueeze(0))              # (B, n)
    rho = torch.exp(logrho) * corrupted
    return -rho.sum() / B


# ----------------------------------------------------------------------
# hard-pipeline metrics for the accept/reject test
# ----------------------------------------------------------------------
def hard_metrics(z_pred, flips, colmask):
    """Fraction of corrupted, unmasked packets exactly repaired + bit acc."""
    B, l, n = flips.shape
    # P(flip)=sigmoid(-z_pred): predict a flip when -z_pred > 0
    pred_flips = ((-z_pred.view(B, l, n)) > 0).float()
    pred_flips = pred_flips * colmask.unsqueeze(0)
    colmask_b = colmask[0].unsqueeze(0).expand(B, n)
    corrupted = (flips.sum(dim=1) > 0).float() * colmask_b
    wrong = ((pred_flips != flips).float().sum(dim=1) > 0).float()
    repaired = (1.0 - wrong) * corrupted
    n_corr = corrupted.sum().clamp_min(1.0)
    repair_rate = (repaired.sum() / n_corr).item()
    bit_acc = 1.0 - ((pred_flips != flips).float() *
                     colmask.unsqueeze(0)).sum().item() / \
        max(colmask.sum().item() * B, 1.0)
    return repair_rate, bit_acc


# ----------------------------------------------------------------------
# misc
# ----------------------------------------------------------------------
def _fix_cross_version_modules(model):
    """Backfill state missing from modules pickled under old torch.

    The released checkpoints were saved with torch 1.10 (paper setup):
    nn.GELU gained `approximate` in torch 1.12, and reversible Performer
    blocks pickle forward-time RNG snapshots (cpu_state / gpu_states)
    that torch>=2 rejects in set_rng_state at backward time. Refresh
    both; in eval mode no random ops run inside the blocks, so the
    recompute is exact.
    """
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.GELU) and not hasattr(m, "approximate"):
            m.approximate = "none"
        if hasattr(nn, "SiLU") and isinstance(m, nn.SiLU) \
                and not hasattr(m, "inplace"):
            m.inplace = False
    fresh = torch.get_rng_state()
    for m in model.modules():
        if hasattr(m, "cpu_state"):
            m.cpu_state = fresh.clone()
        if hasattr(m, "_cuda_in_fwd"):
            m._cuda_in_fwd = False
        if hasattr(m, "gpu_devices"):
            m.gpu_devices = []
        if hasattr(m, "gpu_states"):
            m.gpu_states = []
    return model


def torch_load_model(path, device):
    """torch.load compatible with torch>=2.6 (full-module pickles)."""
    try:
        model = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without the kwarg
        model = torch.load(path, map_location=device)
    return _fix_cross_version_modules(model)


def save_attack(path, param, form, C, sigma, meta):
    np.savez(path, param=param.detach().cpu().numpy(), form=form,
             C=float(C), sigma=float(sigma), **meta)


def load_attack(path, l, n, device):
    """Return the full (l, n) offset matrix A and metadata."""
    d = np.load(path, allow_pickle=True)
    form = str(d["form"])
    param = torch.tensor(d["param"], dtype=torch.float32, device=device)
    A = expand_attack(param, l, n, form)
    return A, form, d
