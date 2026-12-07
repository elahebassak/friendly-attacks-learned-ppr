"""
Offline friendly-attack search against a trained Learned-PPR decoder.

Implements the batch-averaged iterative gradient method (Kurmukova &
Gunduz, AAAI-24, Alg. 1) adapted to the NC matrix setting:

  * the attacked model is the full pipeline
        amplitude -> AWGN -> hard decision -> mask -> syndrome -> Bi-ESANet
    with the hard decision relaxed by a straight-through tanh(y/tau)
    during optimization only (the accept/reject test and all saved
    metrics use the exact hard-decision pipeline);
  * the expectation is over noise AND rateless mask states N' ~ U[k, n]
    (plus the full frame), matching the completion-delay sweep;
  * the attack is searched on the all-zero message (sign adaptation
    makes it valid for all messages; over the induced BSC this means
    evaluation only needs the flip-probability matrix Q(C(1+A)/sigma));
  * two parameterizations: per_packet (a in R^n, one gain per NC packet)
    and full (A in R^{l x n});
  * two objectives: bce (bit-level) and packet (recovery surrogate).

A step is accepted only if the exact hard-pipeline packet-repair rate on
fresh held-out batches improves; otherwise the step size is decayed.
Output: <out>/attack.npz with the parameter, C, sigma and history.
"""
import argparse
import json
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
from friendly.nc_attack_lib import (                     # noqa: E402
    load_or_make_P, build_code_tensors, pc_supports, sigma_from_pr,
    p_rb_from_pr, simulate_attacked_batch, loss_bce, loss_packet,
    hard_metrics, expand_attack, amplitude_from_attack, flip_prob_matrix,
    torch_load_model, save_attack)


def sample_n_prime(k, n, rng):
    """Mask-state distribution matching the completion-delay sweep."""
    if rng.random() < 0.3:
        return n
    return int(rng.integers(k, n + 1))


def evaluate_param(param, form, model, supports, sigma, args, device,
                   n_batches, rng, G=None):
    """Exact hard-pipeline metrics averaged over noise and mask states."""
    rr, ba = [], []
    for _ in range(n_batches):
        n_prime = sample_n_prime(args.k, args.n, rng)
        out = simulate_attacked_batch(
            param.detach(), form, model, supports, sigma, args.tau,
            args.eval_batch, args.l, args.n, n_prime, device,
            hard_eval=True, G=G)
        r, b = hard_metrics(out["z_pred"], out["flips"], out["colmask"])
        rr.append(r)
        ba.append(b)
    return float(np.mean(rr)), float(np.mean(ba))


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model = torch_load_model(args.model_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    P = load_or_make_P(args.k, args.n, args.P_path, seed=args.code_seed)
    G_mat, H = build_code_tensors(args.k, args.n, P)
    supports = [idx.to(device) for idx in pc_supports(H)]
    G_search = G_mat if args.rand_msg else None
    logging.info(f"search messages: "
                 f"{'random codewords' if args.rand_msg else 'all-zero'}")
    sigma = sigma_from_pr(args.p_r, args.l)
    logging.info(f"p_rb={p_rb_from_pr(args.p_r, args.l):.4e}  sigma={sigma:.4f}")

    shape = (args.n,) if args.form == "per_packet" else (args.l, args.n)
    param = torch.zeros(*shape, device=device, requires_grad=True)
    loss_fn = loss_bce if args.loss == "bce" else loss_packet

    base_rr, base_ba = evaluate_param(param, args.form, model, supports,
                                      sigma, args, device,
                                      args.eval_batches, rng, G=G_search)
    logging.info(f"[iter 0] baseline repair_rate={base_rr:.4f} "
                 f"bit_acc={base_ba:.6f}")
    best_param = param.detach().clone()
    best_rr, best_ba = base_rr, base_ba
    eps = args.eps
    history = [{"iter": 0, "repair_rate": base_rr, "bit_acc": base_ba,
                "eps": eps, "accepted": True}]

    t0 = time.time()
    for it in range(1, args.iters + 1):
        # ---- batch-averaged gradient over noise and mask states --------
        param_try = best_param.clone().requires_grad_(True)
        total = 0.0
        for _ in range(args.grad_batches):
            n_prime = sample_n_prime(args.k, args.n, rng)
            out = simulate_attacked_batch(
                param_try, args.form, model, supports, sigma, args.tau,
                args.batch, args.l, args.n, n_prime, device, G=G_search)
            total = total + loss_fn(out["z_pred"], out["flips"],
                                    out["colmask"], args.l, args.n)
        total = total / args.grad_batches
        grad = torch.autograd.grad(total, param_try)[0]
        if args.grad_norm:
            grad = grad / grad.norm().clamp_min(1e-12)

        cand = (best_param - eps * grad).detach()
        if args.clip > 0:
            cand = cand.clamp(-args.clip, args.clip)

        # ---- accept/reject on the exact hard pipeline ------------------
        rr, ba = evaluate_param(cand, args.form, model, supports, sigma,
                                args, device, args.eval_batches, rng,
                                G=G_search)
        # accept on repair-rate improvement; break ties on bit accuracy
        # (analogous to the BER-and/or-BLER rule of AAAI-24 Alg. 1)
        accepted = (rr > best_rr) or (rr == best_rr and ba > best_ba)
        if accepted:
            best_param, best_rr, best_ba = cand, rr, ba
        else:
            eps *= args.eps_decay
        history.append({"iter": it, "repair_rate": rr, "bit_acc": ba,
                        "eps": eps, "accepted": bool(accepted),
                        "loss": float(total.item())})
        if it % args.log_every == 0 or it == args.iters:
            A = expand_attack(best_param, args.l, args.n, args.form)
            _, C = amplitude_from_attack(A)
            logging.info(
                f"[iter {it}] loss={total.item():.4e} cand_rr={rr:.4f} "
                f"best_rr={best_rr:.4f} eps={eps:.2e} C={C:.4f} "
                f"({time.time()-t0:.0f}s)")
        if eps < args.eps_min:
            logging.info("Step size collapsed; stopping early.")
            break

    # ---- final report and save ----------------------------------------
    A = expand_attack(best_param, args.l, args.n, args.form)
    q, C = flip_prob_matrix(A, sigma)
    logging.info(f"final repair_rate {base_rr:.4f} -> {best_rr:.4f} "
                 f"(+{best_rr-base_rr:.4f});  C={C:.4f}")
    if args.form == "per_packet":
        logging.info("per-packet gains (1+a): "
                     + np.array2string((1 + best_param).cpu().numpy(),
                                       precision=3))
    os.makedirs(args.out, exist_ok=True)
    save_attack(os.path.join(args.out, "attack.npz"), best_param, args.form,
                C, sigma,
                {"k": args.k, "n": args.n, "l": args.l, "p_r": args.p_r,
                 "loss": args.loss, "base_repair_rate": base_rr,
                 "final_repair_rate": best_rr,
                 "model_path": args.model_path,
                 "P_path": str(args.P_path)})
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    np.savetxt(os.path.join(args.out, "flip_prob_mean_per_packet.txt"),
               q.mean(dim=0).cpu().numpy())
    logging.info(f"Saved attack to {args.out}/attack.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Friendly attack search")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--P_path", type=str, default=None,
                   help="P matrix used at training (strongly recommended)")
    p.add_argument("--code_seed", type=int, default=42,
                   help="seed for P if --P_path not given")
    p.add_argument("--code_l", dest="l", type=int, default=50)
    p.add_argument("--code_k", dest="k", type=int, default=8)
    p.add_argument("--code_n", dest="n", type=int, default=14)
    p.add_argument("--p_r", type=float, default=0.3)
    p.add_argument("--form", choices=["per_packet", "full"],
                   default="per_packet")
    p.add_argument("--loss", choices=["bce", "packet"], default="packet")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--batch", type=int, default=128,
                   help="noise realizations per gradient batch")
    p.add_argument("--grad_batches", type=int, default=4,
                   help="mask states averaged per gradient step")
    p.add_argument("--eval_batch", type=int, default=256)
    p.add_argument("--eval_batches", type=int, default=8,
                   help="held-out batches for the accept/reject test")
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--eps_decay", type=float, default=0.9)
    p.add_argument("--eps_min", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.5,
                   help="STE tanh temperature")
    p.add_argument("--clip", type=float, default=0.9,
                   help="clamp |A| (keeps amplitudes positive); 0 disables")
    p.add_argument("--grad_norm", type=int, default=1)
    p.add_argument("--rand_msg", type=int, default=1,
                   help="1 (default): search on random codewords "
                        "(in-distribution); 0: legacy all-zero frame")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=str, default="0")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--out", type=str, default="runs/attack/default")
    args = p.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(
                            os.path.join(args.out, "attack_log.txt")),
                            logging.StreamHandler()])
    logging.info(args)
    main(args)
