"""Quantize-dequantize emulation of NVFP4 (and a plain FP8) operands for matrix products.

NVFP4 (arXiv 2509.25149, appendix B): E2M1 elements, one FP8 E4M3 scale per block of 16
elements, one FP32 scale per tensor. In a GEMM the blocks run along the contracted
dimension K of both operands (CUTLASS: "scale factors are applied to GEMM-K dimension").
Products are accumulated in fp32 and returned in the dtype of the left operand.
"""

import torch
from torch import Tensor

E2M1_MAX = 6.0
E2M1_ALT_MAX = 4.0  # block maximum of the alternative scaling in "four over six"
E4M3_MAX = 448.0
BLOCK = 16
TINY = 1e-30  # keeps the scales finite for an all-zero tensor


def round_e2m1(x: Tensor, stochastic=False) -> Tensor:
    """Round |x| <= 6 to the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} (nearest-even or stochastic)."""
    mag = x.abs()
    step = torch.where(mag < 2, 0.5, torch.where(mag < 4, 1.0, 2.0))
    if stochastic:
        return torch.floor(x / step + torch.rand_like(x)) * step
    return torch.round(x / step) * step


def round_e4m3(x: Tensor) -> Tensor:
    """Round x >= 0 to FP8 E4M3 (nearest-even, subnormals below 2^-6, saturating at 448)."""
    exponent = (torch.frexp(x).exponent - 1).clamp(min=-6)
    step = 2.0 ** (exponent - 3)
    return (torch.round(x / step) * step).clamp(max=E4M3_MAX)


def quantize_blocks(blocks: Tensor, block_scale: Tensor, global_enc: Tensor, stochastic: bool) -> Tensor:
    """E2M1 elements times an E4M3 block scale. block_scale is the wanted scale before rounding."""
    block_scale = round_e4m3(block_scale * global_enc) / global_enc
    scaled = torch.where(block_scale > 0, blocks / block_scale, 0.0)
    return round_e2m1(scaled.clamp(-E2M1_MAX, E2M1_MAX), stochastic) * block_scale


def nvfp4(x: Tensor, stochastic=False, four_over_six=False) -> Tensor:
    """NVFP4 quantize-dequantize of x (returned in fp32), blocks of 16 along the last dim.

    four_over_six (Cook et al., arXiv 2512.02010): every block is also quantized with its
    maximum mapped to 4 instead of 6, which gives a more uniform grid near the maximum, and
    the version with the smaller squared error is kept.
    """
    assert x.size(-1) % BLOCK == 0
    x = x.float()
    global_enc = E2M1_MAX * E4M3_MAX / x.abs().max().clamp(min=TINY)
    blocks = x.unflatten(-1, (-1, BLOCK))
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    q = quantize_blocks(blocks, block_amax / E2M1_MAX, global_enc, stochastic)
    if four_over_six:
        q4 = quantize_blocks(blocks, block_amax / E2M1_ALT_MAX, global_enc, stochastic)
        sq_err = lambda y: (y - blocks).square().sum(dim=-1, keepdim=True)
        q = torch.where(sq_err(q4) < sq_err(q), q4, q)
    return q.flatten(-2)


def nvfp4_split(x: Tensor, stochastic=False, block_2d=False) -> tuple[Tensor, Tensor]:
    """NVFP4 quantization of x as (q, scale) with x ~ q * scale, blocks of 16 along the last dim.

    scale is the fp32 tensor scale. q holds the E2M1 elements times their E4M3 block scales,
    which needs at most 6 significant bits and is therefore exact in bf16: a bf16 product of
    two such q, multiplied by both scales afterwards, is what the hardware computes.
    block_2d (for 2D weights): one scale per 16x16 block instead of per 16 elements, so that
    the quantized tensor is the same whichever of its two dimensions is contracted.
    """
    assert x.size(-1) % BLOCK == 0
    x = x.float()
    scale = x.abs().max().clamp(min=TINY) / (E2M1_MAX * E4M3_MAX)
    blocks = (x / scale).unflatten(-1, (-1, BLOCK))
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    if block_2d:
        assert x.ndim == 2 and x.size(0) % BLOCK == 0
        block_amax = block_amax.unflatten(0, (-1, BLOCK)).amax(dim=1, keepdim=True).expand(-1, BLOCK, -1, -1).flatten(0, 1)
    q = quantize_blocks(blocks, block_amax / E2M1_MAX, 1.0, stochastic)
    return q.flatten(-2), scale


def fp8(x: Tensor) -> Tensor:
    """FP8 E4M3 quantize-dequantize with a single scale per tensor (amax -> 448)."""
    x = x.float()
    amax = x.abs().max()
    if amax == 0:
        return x
    scale = E4M3_MAX / amax
    return torch.sign(x) * round_e4m3(x.abs() * scale) / scale


_hadamard = {}  # device -> orthonormal 16x16 Hadamard matrix


def hadamard16(device) -> Tensor:
    if device not in _hadamard:
        H = torch.ones(1, 1, device=device)
        while H.size(0) < BLOCK:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _hadamard[device] = H / BLOCK**0.5
    return _hadamard[device]


def rotate_blocks(x: Tensor, Q: Tensor) -> Tensor:
    """Multiply every block of 16 along the last dim of x by the 16x16 matrix Q from the right."""
    return (x.unflatten(-1, (-1, BLOCK)) @ Q).flatten(-2)


def fp4_matmul(L: Tensor, R: Tensor, stochastic=False, hadamard=False, four_over_six=False) -> Tensor:
    """L @ R with both operands in NVFP4.

    hadamard: before quantizing, rotate the contracted dimension of both operands with an
    orthogonal matrix Q made of 16x16 blocks (random signs times a Hadamard matrix, drawn per
    product), using L R = (L Q)(Q^T R). The blocks coincide with the NVFP4 scale blocks.
    """
    Lf, Rt = L.float(), R.mT.float()
    if hadamard:
        signs = torch.randint(0, 2, (BLOCK, 1), device=L.device) * 2.0 - 1
        Q = signs * hadamard16(L.device)
        Lf, Rt = rotate_blocks(Lf, Q), rotate_blocks(Rt, Q)
    quantize = lambda x: nvfp4(x, stochastic, four_over_six)
    return (quantize(Lf) @ quantize(Rt).mT).to(L.dtype)


def fp8_matmul(L: Tensor, R: Tensor) -> Tensor:
    return (fp8(L) @ fp8(R)).to(L.dtype)
