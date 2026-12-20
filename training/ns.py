"""Newton-Schulz orthogonalization with a selectable precision for each matrix product.

One iteration has three matrix products (GEMMs):
    gram:    A = X X^T
    square:  A A          (used in B = b A + c A A)
    apply:   B X          (used in X <- a X + B X)
"""

from functools import partial

import torch
from torch import Tensor

from fp4 import fp4_matmul, fp8_matmul

GEMMS = ("gram", "square", "apply")
# coefficients (a, b, c) and number of iterations
TRAIN_NS = dict(coeffs=(2, -1.5, 0.5), steps=12)  # used in train_gpt_simple.py, converges to the polar factor
MUON_NS = dict(coeffs=(3.4445, -4.7750, 2.0315), steps=5)  # standard Muon quintic
CUBIC_NS = dict(coeffs=(1.5, -0.5, 0), steps=20)  # cubic: no square GEMM, stable up to sigma = sqrt(5)


def bf16_matmul(L: Tensor, R: Tensor) -> Tensor:
    return L @ R


MATMULS = dict(bf16=bf16_matmul, fp8=fp8_matmul, fp4=fp4_matmul,
               fp4sr=partial(fp4_matmul, stochastic=True),  # stochastic rounding
               fp4had=partial(fp4_matmul, hadamard=True),  # random 16x16 Hadamard rotation
               fp446=partial(fp4_matmul, four_over_six=True),  # "four over six" block scaling
               fp4had46=partial(fp4_matmul, hadamard=True, four_over_six=True))  # arXiv 2607.04422


def shift_value(shift, A: Tensor, X: Tensor) -> Tensor:
    """The scalar alpha around which the shifted iteration expands its polynomial (0-dim, fp32)."""
    if shift == "trace":  # mean eigenvalue of the computed Gram matrix: minimizes |A - alpha I|_F
        return A.diagonal().float().mean()
    if shift == "norm":  # the same quantity from the input of the iteration: |X|_F^2 / m
        return X.float().square().sum() / X.size(0)
    return torch.tensor(float(shift), device=A.device)


def ns_iteration(X: Tensor, coeffs, mm, diag_split=False, shift=None, shift_fp32=False, shift_B=False):
    """One iteration X <- (a I + b A + c A^2) X with A = X X^T, for X with at most as many rows
    as columns. mm maps the name of a GEMM to its matmul function. Returns (alpha, new X), where
    alpha is the shift that was used (None unless shift is given). Options: see newton_schulz.
    """
    a, b, c = coeffs
    dtype = X.dtype
    A = mm("gram")(X, X.mT)
    if diag_split:
        d = A.diagonal()
        O = A - torch.diag(d)
        A2 = torch.diag(d * d) + d[:, None] * O + O * d[None, :] + mm("square")(O, O)
        B = b * A + c * A2
        dB = B.diagonal()
        return None, (a + dB)[:, None] * X + mm("apply")(B - torch.diag(dB), X)
    if shift is not None:
        scalar = torch.promote_types(dtype, torch.float32)  # scalars are fp32 next to bf16 tensors
        ew = scalar if shift_fp32 else dtype  # dtype of the elementwise work
        alpha = shift_value(shift, A, X).to(ew).to(scalar)  # exactly the value subtracted below
        R = A.diagonal_scatter((A.diagonal().to(ew) - alpha).to(dtype))
        a_shift, b_shift = a + b * alpha + c * alpha**2, b + 2 * c * alpha
        B = (b_shift * R.to(ew) + (mm("square")(c * R, R).to(ew) if c != 0 else 0)).to(dtype)
        if shift_B:  # B has the diagonal of c R^2 again: move its mean into the scalar term as well
            beta = B.diagonal().float().mean().to(ew).to(scalar)
            B = B.diagonal_scatter((B.diagonal().to(ew) - beta).to(dtype))
            a_shift = a_shift + beta
        return alpha, (a_shift * X.to(ew) + mm("apply")(B, X).to(ew)).to(dtype)
    B = b * A + (mm("square")(c * A, A) if c != 0 else 0)
    return None, a * X + mm("apply")(B, X)


def newton_schulz(G: Tensor, coeffs=TRAIN_NS["coeffs"], steps=TRAIN_NS["steps"], precision=None,
                  diag_split=False, clip_quantile=None, shift=None, shift_fp32=False, shift_B=False,
                  dtype=torch.bfloat16, history=None) -> Tensor:
    """Approximate polar factor of the matrix G. All tensors are held in bf16 between GEMMs.

    precision: maps (iteration, gemm) -> key of MATMULS for the operands of that GEMM; missing
    entries (or precision=None) use bf16, which reproduces train_gpt_simple.py.
    diag_split: evaluate the same polynomial with the diagonals of A and B applied elementwise,
    so that the operands of the square and apply GEMMs have zero diagonal.
    clip_quantile: clamp the entries of G to +- this quantile of their absolute values before
    the iteration (outlier suppression of ROOT, arXiv 2511.20626).
    shift: evaluate the same polynomial around a scalar alpha, with R = A - alpha I in place of
    A in the square and apply GEMMs: P(A) = P(alpha) I + P'(alpha) R + c R^2. A number is a
    fixed alpha (0 is the plain iteration); "trace" and "norm" recompute alpha in every
    iteration (see shift_value).
    shift_fp32: do the elementwise work of the shifted iteration in fp32 instead of bf16
    (operands and results of the GEMMs stay in bf16).
    shift_B: also subtract the mean diagonal of B = b~ R + c R^2 before the apply GEMM and add
    it to the scalar term (a second scalar shift, on the left operand of the apply GEMM).
    dtype: dtype of all tensors; float64 with precision=None gives the iteration without
    low-precision rounding.
    history: a list that receives (alpha, X) for the normalized input (alpha None) and after
    every iteration (alpha: the shift it used), with X oriented to have at most as many rows
    as columns.
    """
    assert G.ndim == 2 and not (diag_split and shift is not None)
    precision = precision or {}
    if clip_quantile is not None:
        threshold = torch.quantile(G.abs().float().flatten(), clip_quantile)
        G = G.clamp(-threshold, threshold)
    X = G.to(dtype)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if history is not None:
        history.append((None, X))
    for k in range(steps):
        mm = lambda gemm: MATMULS[precision.get((k, gemm), "bf16")]
        alpha, X = ns_iteration(X, coeffs, mm, diag_split, shift, shift_fp32, shift_B)
        if history is not None:
            history.append((alpha, X))
    return X.mT if transposed else X


def uniform_precision(steps: int, gemms=GEMMS, iterations=None, dtype="fp4") -> dict:
    """Precision map that uses `dtype` for the given GEMMs in the given iterations."""
    iterations = range(steps) if iterations is None else iterations
    return {(k, g): dtype for k in iterations for g in gemms}


def _modes(scheme: dict) -> dict:
    """The precision variants of one NS scheme, as keyword arguments of newton_schulz."""
    steps = scheme["steps"]
    return dict(
        bf16=dict(scheme),
        fp4=dict(scheme, precision=uniform_precision(steps)),
        fp4diag=dict(scheme, precision=uniform_precision(steps), diag_split=True),
        fp4diag_polish1=dict(scheme, precision=uniform_precision(steps, iterations=range(steps - 1)), diag_split=True),
        fp4had46=dict(scheme, precision=uniform_precision(steps, dtype="fp4had46")),
        fp4shift=dict(scheme, precision=uniform_precision(steps), shift="trace"),  # adaptive shift
        fp4shift1=dict(scheme, precision=uniform_precision(steps), shift=1.0),  # fixed identity shift
    )


# NS variants for training (NS_MODE in train_gpt_simple.py). "fp4", ... use the 12-step iteration
# of the training script ("bf16" there is the script's own function), "muon5_bf16", "muon5_fp4",
# ... the 5-step Muon quintic.
NS_MODES = {name: kwargs for name, kwargs in _modes(TRAIN_NS).items() if name != "bf16"}
NS_MODES.update({f"muon5_{name}": kwargs for name, kwargs in _modes(MUON_NS).items()})
