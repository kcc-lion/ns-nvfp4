# NVFP4 Newton–Schulz with an adaptive shift

Code for the blog post *Towards numerically stable NVFP4 Newton-Schulz Orthogonalization*
(Kai Lion, 2026). A standalone version is contained as HTML file in this repo. 

Muon orthogonalizes its momentum matrices with Newton–Schulz (NS), usually in BF16. With
all three matrix products of an iteration in NVFP4, another iteration can make the result
*less* orthogonal. The adaptive shift subtracts the mean of the Gram matrix's diagonal
before the other two products and adjusts two coefficients so that the polynomial stays
the same. All three products remain in NVFP4.

Everything is in one file, `nvfp4_newton_schulz.py`, which needs only PyTorch:

- `nvfp4(x)` quantizes a tensor to NVFP4 and back.
- `mm4(L, R)` is a matrix product with both operands in NVFP4.
- `ns_step` and `ns_step_shift` are one iteration of plain NS and of the adaptive shift.
- `newton_schulz(M, ...)` runs the whole iteration with BF16 or NVFP4 products.
- `orthogonality_error(X)` is the error measure of the post.

NVFP4 is **emulated**: operands are quantized and converted back, and the product itself
runs in FP32. The code runs on any GPU or on a CPU, and it says nothing about speed.

The scripts of the training runs in the post are in [`training/`](training/README.md).

## Demo

    python nvfp4_newton_schulz.py

This runs twelve iterations with (a, b, c) = (2, −1.5, 0.5) on a synthetic 768 × 3072
matrix and prints the orthogonality error after every iteration. The matrix has singular
values 1, 1/2, 1/3, ... and random singular vectors, as a stand-in for a momentum matrix
with a few strong directions and many weak ones.

```
orthogonality error of a 768 x 3072 matrix with singular values 1/i (cpu)
iteration            BF16     plain NVFP4   NVFP4 + shift
        0          0.9990          0.9990          0.9990
        1          0.9977          0.9977          0.9977
        2          0.9952          0.9952          0.9952
        3          0.9901          0.9901          0.9902
        4          0.9800          0.9800          0.9801
        5          0.9598          0.9597          0.9599
        6          0.9197          0.9197          0.9202
        7          0.8413          0.8414          0.8419
        8          0.6927          0.6937          0.6942
        9          0.4383          0.4463          0.4430
       10          0.1275          0.1977          0.1490
       11          0.0063          0.2287          0.0685
       12          0.0060          0.2305          0.0685
largest singular value after the last iteration
                   1.0047          1.2752          1.0724
```

The three columns agree closely up to iteration nine. BF16 then converges. Plain NVFP4
reaches 0.20 at iteration ten and gets worse again, and its largest singular value ends at
1.28. With the shift the error ends at 0.07. This is the pattern of the first figure in
the post, which uses a real momentum matrix.

The demo takes about ten seconds on a CPU and uses a GPU if there is one. The last digits
can differ between machines (see "Reproducing the post" below).

## Usage

```python
import torch
from nvfp4_newton_schulz import MUON5, NS12, mm4, newton_schulz

M = torch.randn(768, 3072)                               # for example a momentum matrix
O_bf16 = newton_schulz(M, **NS12, mm=torch.matmul)       # BF16 products
O_plain = newton_schulz(M, **NS12, mm=mm4)               # all three products in NVFP4
O_shift = newton_schulz(M, **NS12, mm=mm4, shift=True)   # NVFP4 with the adaptive shift
O_muon = newton_schulz(M, **MUON5, mm=mm4, shift=True)   # Muon's five-step polynomial
```

- `NS12` is twelve iterations of (2, −1.5, 0.5), `MUON5` five iterations of
  (3.4445, −4.775, 2.0315).
- `newton_schulz` takes one 2D matrix of any orientation and returns BF16. Both dimensions
  have to be multiples of 16, the NVFP4 block size.
- In Muon, it takes the place of the BF16 Newton–Schulz call on the momentum matrix.
- On hardware with NVFP4 kernels, pass the native product as `mm` instead of `mm4`.

## The adaptive shift

One plain iteration computes

    A = X Xᵀ,    B = b A + c A²,    X₊ = a X + B X

The shift writes A = αI + R with α = tr(A)/m, the mean of the diagonal, and evaluates the
same polynomial with R in the two products that follow:

```python
A = mm(X, X.mT)
alpha = A.diagonal().float().mean().to(X.dtype).float()
R = A.diagonal_scatter(A.diagonal() - alpha)
a_shift = a + b * alpha + c * alpha**2
b_shift = b + 2 * c * alpha
C = b_shift * R + mm(c * R, R)
X_next = a_shift * X + mm(C, X)
```

The extra work is m subtractions on the diagonal and a few scalar operations. α is computed
in FP32, rounded to BF16 once, and that same value is subtracted from the diagonal and
used for the two coefficients. X is stored in BF16 between the products. The post derives
the coefficients and explains why this reduces the rounding error.

## The emulation

- **Elements:** FP4 (E2M1), with the values 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4 and ±6, rounded
  to nearest with ties to even.
- **Scales:** 16 consecutive elements share a scale stored in FP8 (E4M3), chosen so that
  the largest magnitude in the block maps to 6. One FP32 scale per tensor maps the largest
  block scale to 448, the largest FP8 value.
- **Products:** the blocks run along the dimension that is summed over, the columns of the
  left operand and the rows of the right one. The quantized operands are multiplied in
  FP32 and the result is rounded to BF16.
- **Source:** the format follows appendix B of "Pretraining Large Language Models with
  NVFP4" (arXiv:2509.25149). It has not been compared with a native NVFP4 kernel, which may
  differ in details such as the rounding of the scales or the accumulation.

The rounding example of the post, a block that holds one diagonal entry and three small
inner products:

```python
>>> x = torch.zeros(16); x[:4] = torch.tensor([1.0, 0.03, -0.02, 0.01])
>>> nvfp4(x)[:4]
tensor([1., 0., -0., 0.])
>>> x[0] = 0
>>> nvfp4(x)[:4]
tensor([ 0.0000,  0.0300, -0.0200,  0.0100])
```

## Reproducing the post

- **Training runs:** the scripts of the 36 runs, including the NVFP4 emulation of the
  model's linear layers, are in [`training/`](training/README.md). One run takes 1.5 to
  3 hours on an H100.
- **Not included:** the 1,032 momentum matrices of the replay (7.6 GB), which were saved
  from one BF16 training run, and the scripts of the replay. The replay numbers of the
  post cannot be reproduced from this repository alone.
- **Same implementation:** this file was extracted from the code of the experiments. On
  six of the saved momentum matrices it gives bit-identical iterates to that code, for both
  polynomials and for BF16, plain NVFP4 and the adaptive shift (checked on a CPU).
- **Device dependence:** FP32 sums are evaluated in a different order on different devices,
  and one flipped rounding can change the later iterations. Plain NVFP4 is the most
  sensitive. For the matrix in the post's first figure it ends at an orthogonality error
  of 0.320 on an H100 and 0.302 on a CPU; with the shift the two are 0.074 and 0.073.

Tested with Python 3.12 and PyTorch 2.10.

## Citation

```bibtex
@misc{lion2026nvfp4,
  author = {Lion, Kai},
  title  = {Towards numerically stable NVFP4 Newton-Schulz Orthogonalization},
  year   = {2026},
  note   = {Blog post}
}
```
