"""Newton-Schulz orthogonalization with emulated NVFP4 matrix products: the plain iteration
and the adaptive shift.

Companion code to the blog post "Towards numerically stable NVFP4 Newton-Schulz
Orthogonalization". Three parts:

    1. NVFP4 emulation   nvfp4() quantizes a tensor to NVFP4 and back, mm4() is a matrix
                         product with both operands in NVFP4
    2. Newton-Schulz     ns_step() is the plain iteration, ns_step_shift() the adaptive shift,
                         newton_schulz() runs either one with BF16 or NVFP4 products
    3. Demo              orthogonality error after every iteration on a synthetic matrix

usage: python nvfp4_newton_schulz.py        (runs the demo, on the GPU if there is one)
"""

import torch
from torch import Tensor

# ---------------------------------------------------------------------------------------
# 1. NVFP4 emulation
#
# NVFP4 stores every element in four bits (FP4 E2M1: sign, two exponent bits, one mantissa
# bit). 16 consecutive elements share a scale stored in FP8 (E4M3), and the whole tensor has
# one more scale in FP32. In a matrix product the blocks of 16 run along the dimension that
# is summed over. Here every operand is quantized and converted back to FP32, and the
# product itself is an ordinary FP32 product.
# ---------------------------------------------------------------------------------------

FP4_MAX = 6.0  # largest FP4 value
FP8_MAX = 448.0  # largest FP8 (E4M3) value
BLOCK = 16  # elements that share one scale
TINY = 1e-30  # keeps the scales finite for an all-zero tensor


def round_fp4(x: Tensor) -> Tensor:
    """Round |x| <= 6 to the nearest FP4 value: 0, 0.5, 1, 1.5, 2, 3, 4 or 6 (ties to even)."""
    mag = x.abs()
    step = torch.where(mag < 2, 0.5, torch.where(mag < 4, 1.0, 2.0))
    return torch.round(x / step) * step


def round_fp8(x: Tensor) -> Tensor:
    """Round x >= 0 to the nearest FP8 E4M3 value (ties to even, saturating at 448)."""
    exponent = (torch.frexp(x).exponent - 1).clamp(min=-6)  # subnormals below 2^-6
    step = 2.0 ** (exponent - 3)  # three mantissa bits
    return (torch.round(x / step) * step).clamp(max=FP8_MAX)


def nvfp4(x: Tensor) -> Tensor:
    """Quantize x to NVFP4 and back. Blocks of 16 along the last dimension, result in FP32."""
    assert x.size(-1) % BLOCK == 0, "the last dimension has to be a multiple of 16"
    x = x.float()
    tensor_scale = FP4_MAX * FP8_MAX / x.abs().max().clamp(min=TINY)  # FP32 scale of the tensor
    blocks = x.unflatten(-1, (-1, BLOCK))
    block_scale = blocks.abs().amax(dim=-1, keepdim=True) / FP4_MAX  # maps the largest entry to 6
    block_scale = round_fp8(block_scale * tensor_scale) / tensor_scale  # the scale is stored in FP8
    scaled = torch.where(block_scale > 0, blocks / block_scale, 0.0)
    return (round_fp4(scaled.clamp(-FP4_MAX, FP4_MAX)) * block_scale).flatten(-2)


def mm4(L: Tensor, R: Tensor) -> Tensor:
    """L @ R with both operands in NVFP4, accumulated in FP32, returned in the dtype of L.

    The blocks of 16 run along the summed dimension: the columns of L and the rows of R.
    """
    return (nvfp4(L) @ nvfp4(R.mT).mT).to(L.dtype)


# ---------------------------------------------------------------------------------------
# 2. Newton-Schulz
#
# One iteration is X <- (a I + b A + c A^2) X with A = X X^T: three matrix products.
# X is stored in BF16 between the products, and `mm` is the matrix product: torch.matmul
# for BF16 products, mm4 for emulated NVFP4 products.
# ---------------------------------------------------------------------------------------

NS12 = dict(coeffs=(2.0, -1.5, 0.5), steps=12)  # every nonzero singular value converges to one
MUON5 = dict(coeffs=(3.4445, -4.7750, 2.0315), steps=5)  # Muon's usual five steps: a band around one
EPS = 1e-7  # avoids a division by zero when the input is normalized


def ns_step(X: Tensor, a: float, b: float, c: float, mm) -> Tensor:
    """Plain iteration."""
    A = mm(X, X.mT)
    B = b * A + mm(c * A, A)
    return a * X + mm(B, X)


def ns_step_shift(X: Tensor, a: float, b: float, c: float, mm) -> Tensor:
    """Adaptive shift: the same polynomial, evaluated with R = A - alpha I in place of A.

    alpha is the mean of the diagonal of A. It is computed in FP32, rounded to BF16 once,
    and that same value is subtracted from the diagonal and used for the coefficients.
    """
    A = mm(X, X.mT)
    alpha = A.diagonal().float().mean().to(X.dtype).float()
    R = A.diagonal_scatter(A.diagonal() - alpha)
    a_shift = a + b * alpha + c * alpha**2
    b_shift = b + 2 * c * alpha
    C = b_shift * R + mm(c * R, R)
    return a_shift * X + mm(C, X)


def newton_schulz(M: Tensor, coeffs=NS12["coeffs"], steps=NS12["steps"], mm=mm4, shift=False,
                  history=None) -> Tensor:
    """Approximately orthogonalize the matrix M (2D, any shape), returned in BF16.

    mm: matrix product of all three products, torch.matmul (BF16) or mm4 (NVFP4).
    shift: use the adaptive shift instead of the plain iteration.
    history: a list that receives X after the normalization and after every iteration
    (with at most as many rows as columns, i.e. transposed if M is tall).
    """
    assert M.ndim == 2
    X = M.to(torch.bfloat16)
    tall = X.size(0) > X.size(1)
    if tall:  # iterate on the wide orientation, where X X^T is the smaller Gram matrix
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + EPS)  # all singular values at most one
    step = ns_step_shift if shift else ns_step
    if history is not None:
        history.append(X)
    for _ in range(steps):
        X = step(X, *coeffs, mm)
        if history is not None:
            history.append(X)
    return X.mT if tall else X


def orthogonality_error(X: Tensor) -> float:
    """|X X^T - I|_F / sqrt(m) for X with m rows and at least m columns, evaluated in FP64."""
    X = X.double()
    m = X.size(0)
    assert m <= X.size(1)
    return ((X @ X.mT - torch.eye(m, dtype=X.dtype, device=X.device)).norm() / m**0.5).item()


# ---------------------------------------------------------------------------------------
# 3. Demo
# ---------------------------------------------------------------------------------------

DEMO = dict(rows=768, cols=3072, seed=0, **NS12)
METHODS = {  # column of the table -> keyword arguments of newton_schulz
    "BF16": dict(mm=torch.matmul),
    "plain NVFP4": dict(mm=mm4),
    "NVFP4 + shift": dict(mm=mm4, shift=True),
}


def power_law_matrix(rows: int, cols: int, seed: int) -> Tensor:
    """Matrix with singular values 1, 1/2, 1/3, ... and random singular vectors.

    A stand-in for a momentum matrix: a few strong directions and a long tail of weak ones.
    """
    gen = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(rows, rows, dtype=torch.float64, generator=gen))[0]
    V = torch.linalg.qr(torch.randn(cols, rows, dtype=torch.float64, generator=gen))[0]
    S = 1 / torch.arange(1, rows + 1, dtype=torch.float64)
    return (U * S @ V.mT).float()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    M = power_law_matrix(DEMO["rows"], DEMO["cols"], DEMO["seed"]).to(device)
    iterates = {}  # method -> X after every iteration
    for name, kwargs in METHODS.items():
        iterates[name] = []
        newton_schulz(M, DEMO["coeffs"], DEMO["steps"], history=iterates[name], **kwargs)

    print(f"orthogonality error of a {DEMO['rows']} x {DEMO['cols']} matrix with singular values 1/i ({device})")
    print("iteration" + "".join(f"{name:>16s}" for name in METHODS))
    for k in range(DEMO["steps"] + 1):
        print(f"{k:9d}" + "".join(f"{orthogonality_error(iterates[name][k]):16.4f}" for name in METHODS))
    print("largest singular value after the last iteration")
    print(" " * 9 + "".join(f"{torch.linalg.matrix_norm(iterates[name][-1].double(), 2).item():16.4f}" for name in METHODS))
