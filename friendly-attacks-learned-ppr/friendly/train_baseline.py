"""
Trainer for the Learned-PPR (Bi-ESANet) baseline decoder.

Wraps the authors' model (third_party/learned_ppr/Model_linear.py) with a
portable training loop:
  * the coefficient matrix P is generated from --seed (and saved next to the
    checkpoint) or loaded from --P_path;
  * the packet loss probability p_r is an argument;
  * --steps_per_epoch sets the epoch length (default 10000 x batch 32).

Default protocol (used for every decoder in the paper and rebuttal):
single-stage rateless training, 60 epochs with rateless suffix masking,
Adam lr 1e-4 with cosine annealing; best_model = best test-loss epoch.

A two-stage variant (--stage1_epochs E1 full-frame epochs, then
--stage2_epochs E2 rateless fine-tuning, each stage with a fresh optimizer)
is kept for completeness. In our experiments it gave a clearly worse
completion delay than single-stage training, so it is off by default.
"""
from __future__ import print_function
import argparse
import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils import data
from torch.utils.data import DataLoader

import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE = os.path.join(_ROOT, "third_party", "learned_ppr")
sys.path[:0] = [_ROOT, _BASE]
if not os.path.exists(os.path.join(_BASE, "Codes.py")):
    sys.exit("Learned-PPR baseline code not found in third_party/learned_ppr/ "
             "- see third_party/README.md")
from Codes import bin_to_sign, sign_to_bin, BER, FER  # noqa: E402
from Model_linear import ECC_Transformer               # noqa: E402
from friendly.nc_attack_lib import (                   # noqa: E402
    load_or_make_P, get_generate_matrix, get_pc_matrix, p_rb_from_pr)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NCDataset(data.Dataset):
    """On-the-fly NC frames.

    Two training regimes (the original Learned-PPR protocol):
      * rateless=False -> "fixed-N" stage: full frames, all N packets
        present (no masking). Used for the first 50 epochs.
      * rateless=True  -> "rateless" stage: random suffix masking
        (30% full, else a random suffix of parity packets erased).
        Used for the 10 fine-tuning epochs.
    """

    def __init__(self, code, length, P, p_r, rateless=True):
        self.code, self.len, self.p_r = code, length, p_r
        self.rateless = rateless
        self.generator_matrix = torch.tensor(
            get_generate_matrix(code.k, P), dtype=torch.long)          # (k,n)
        self.pc_matrix = torch.tensor(
            get_pc_matrix(code.n - code.k, P), dtype=torch.long)       # (n,n-k)
        self.p_rb = p_rb_from_pr(p_r, code.l)

    def __len__(self):
        return self.len

    def get_mask(self):
        if not self.rateless:
            # fixed-N stage: every packet transmitted (full frame)
            return torch.ones(self.code.l, self.code.n)
        if np.random.random() < 0.3:
            mask_length = 0
        else:
            mask_length = int(np.ceil((self.code.n - self.code.k)
                                      * np.random.random()))
        m = torch.cat((torch.ones(1, self.code.n - mask_length),
                       torch.zeros(1, mask_length)), 1)
        return m.repeat(self.code.l, 1)

    def __getitem__(self, index):
        m = torch.randint(0, 2, (self.code.l, self.code.k))
        x = torch.matmul(m, self.generator_matrix) % 2
        mask = self.get_mask()
        x = x * mask
        z = torch.Tensor(np.random.binomial(
            1, self.p_rb, (self.code.l, self.code.n)))
        z = z * mask
        z = bin_to_sign(z)
        y = bin_to_sign(x) * z
        syndrome = torch.matmul(sign_to_bin(torch.sign(y)).long(),
                                self.pc_matrix) % 2
        syndrome = bin_to_sign(syndrome)
        return (x.reshape(-1).float(), y.reshape(-1).float(),
                y.float(), syndrome.float(),
                y.T.contiguous().float(), syndrome.T.contiguous().float(),
                mask.bool())


def train_epoch(model, device, loader, optimizer, epoch, lr):
    model.train()
    cum_loss = cum_ber = cum_fer = cum_samples = 0
    t = time.time()
    for bi, (x, y, mag, syn, magT, synT, mask) in enumerate(loader):
        z_mul = y * bin_to_sign(x)
        z_pred = model(mag.to(device), syn.to(device),
                       magT.to(device), synT.to(device))
        loss, x_pred = model.loss(-z_pred, z_mul.to(device), y.to(device))
        model.zero_grad()
        loss.backward()
        optimizer.step()
        ber = BER(x_pred, x.to(device), mask.to(device))
        fer = FER(x_pred, x.to(device))
        bs = x.shape[0]
        cum_loss += loss.item() * bs
        cum_ber += ber * bs
        cum_fer += fer * bs
        cum_samples += bs
        if (bi + 1) % 500 == 0 or bi == len(loader) - 1:
            logging.info(
                f"Epoch {epoch} batch {bi+1}/{len(loader)}: LR={lr:.2e} "
                f"Loss={cum_loss/cum_samples:.2e} BER={cum_ber/cum_samples:.2e} "
                f"FER={cum_fer/cum_samples:.2e}")
    logging.info(f"Epoch {epoch} train time {time.time()-t:.1f}s")
    return cum_loss / cum_samples


@torch.no_grad()
def test_epoch(model, device, loader):
    model.eval()
    tot = cnt = real = 0.0
    loss = None
    for x, y, mag, syn, magT, synT, mask in loader:
        z_mul = y * bin_to_sign(x)
        z_pred = model(mag.to(device), syn.to(device),
                       magT.to(device), synT.to(device))
        loss, x_pred = model.loss(-z_pred, z_mul.to(device), y.to(device))
        real += BER(sign_to_bin(y).to(device), x.to(device), mask.to(device))
        tot += BER(x_pred, x.to(device), mask.to(device))
        cnt += 1
    logging.info(f"Test: RealBER={real/cnt:.2e} PredBER={tot/cnt:.2e}")
    return loss


def make_loaders(args, P, rateless):
    """Build train/test loaders for one training stage."""
    train = DataLoader(
        NCDataset(args.code, args.batch_size * args.steps_per_epoch, P,
                  args.p_r, rateless=rateless),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    test = DataLoader(
        NCDataset(args.code, args.test_len, P, args.p_r, rateless=rateless),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    return train, test


def train_two_stage(model, args, P, device):
    """Original Learned-PPR protocol: stage 1 fixed-N (full frames),
    then stage 2 rateless-masking fine-tuning. Each stage gets its OWN
    fresh optimizer and cosine schedule, so the fine-tuning stage learns
    at a real rate (a single 60-epoch cosine would anneal to ~1e-6 before
    stage 2 even starts, starving the rateless adaptation). best_model is
    selected among stage-2 (rateless) epochs only, so the deployed
    decoder is always rateless-capable."""
    logging.info(f"# params: "
                 f"{int(np.sum([np.prod(p.shape) for p in model.parameters()]))}")
    epoch = 0
    best = float("inf")
    for n_ep, rateless, tag, lr in [
            (args.stage1_epochs, False, "fixed-N", args.lr),
            (args.stage2_epochs, True, "rateless", args.finetune_lr)]:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, n_ep),
                                      eta_min=1e-6)
        train_loader, test_loader = make_loaders(args, P, rateless)
        logging.info(f"===== stage: {tag} ({n_ep} epochs, lr={lr:g}) =====")
        if rateless:
            best = float("inf")          # select best among rateless epochs
        for _ in range(n_ep):
            epoch += 1
            train_epoch(model, device, train_loader, optimizer, epoch,
                        scheduler.get_last_lr()[0])
            scheduler.step()
            test_loss = test_epoch(model, device, test_loader)
            if rateless and test_loss < best:
                best = test_loss
                torch.save(model, os.path.join(args.path, "best_model"))
            torch.save(model, os.path.join(args.path, f"model_{epoch}"))
    # safety: if stage 2 had 0 epochs, fall back to the final model
    if not os.path.exists(os.path.join(args.path, "best_model")):
        torch.save(model, os.path.join(args.path, "best_model"))


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = load_or_make_P(args.code.k, args.code.n, args.P_path,
                       seed=args.seed, save_dir=args.path)
    model = ECC_Transformer(args, dropout=0).to(device)
    if args.checkpoint:
        from friendly.nc_attack_lib import torch_load_model
        model = torch_load_model(args.checkpoint, device)
    train_two_stage(model, args, P, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Learned-PPR baseline trainer")
    p.add_argument("--stage1_epochs", type=int, default=0,
                   help="fixed-N (full-frame) epochs")
    p.add_argument("--stage2_epochs", type=int, default=60,
                   help="rateless-masking fine-tuning epochs")
    p.add_argument("--test_len", type=int, default=32000)
    p.add_argument("--steps_per_epoch", type=int, default=10000,
                   help="train_len = batch_size * steps_per_epoch")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--finetune_lr", type=float, default=1e-4,
                   help="fresh LR for the rateless fine-tuning stage")
    p.add_argument("--gpus", type=str, default="0")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--p_r", type=float, default=0.3,
                   help="packet loss probability (paper p_r)")
    p.add_argument("--code_l", type=int, default=50, help="bits per packet M")
    p.add_argument("--code_k", type=int, default=8, help="source packets K")
    p.add_argument("--code_n", type=int, default=15, help="buffer size N")
    p.add_argument("--P_path", type=str, default=None,
                   help="optional path to an existing P matrix txt")
    p.add_argument("--N_dec", type=int, default=6)
    p.add_argument("--d_model", type=int, default=32)
    p.add_argument("--h", type=int, default=8)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--out_root", type=str, default="runs/train")
    args = p.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    set_seed(args.seed)

    class Code:
        pass
    code = Code()
    code.l, code.k, code.n = args.code_l, args.code_k, args.code_n
    args.code = code

    model_dir = os.path.join(
        args.out_root,
        f"RLC__n_{args.code_n}_k_{args.code_k}_l_{args.code_l}"
        f"__pr_{args.p_r}__" + datetime.now().strftime("%d_%m_%Y_%H_%M_%S"))
    os.makedirs(model_dir, exist_ok=True)
    args.path = model_dir
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(
                            os.path.join(model_dir, "logging.txt")),
                            logging.StreamHandler()])
    logging.info(f"Model dir: {model_dir}")
    logging.info(args)
    main(args)
