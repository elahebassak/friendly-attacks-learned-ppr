# Learned-PPR baseline (not included)

Training, the friendly-attack search and the completion-delay evaluation run the
Learned-PPR (Bi-ESANet) decoder of

> H. Shen, Q. T. Sun, Z. Li, H. Qi, Y. Cheng, F. Meng, Y. Wang and Y. Liang,
> "A Learned-PPR decoding scheme for partial packet recovery in network coding,"
> IEEE Internet of Things Journal, vol. 13, no. 10, 2026,

which builds on the Error Correction Code Transformer (ECCT) of Choukroun and Wolf
(NeurIPS 2022). That code is not redistributed here. Obtain it from its authors
and copy these files into `third_party/learned_ppr/`:

```
third_party/learned_ppr/
  Codes.py              bin_to_sign, sign_to_bin, BER, FER, full_rank
  Model_linear.py       ECC_Transformer (Bi-ESANet)
  performer_pytorch/    efficient-attention package used by Model_linear.py
  LICENSE               the baseline's license
```

The scripts add `third_party/learned_ppr/` to the Python path automatically and
stop with a clear message if `Codes.py` is missing. The released checkpoint and
coefficient matrix (`best_model`, `P_15_8.txt`) are likewise obtained from the
authors; pass their paths with `MODEL=` and `PMAT=`.

`analysis/rebuttal_analysis.py` and the published results in `results/` do not
need any of this.
