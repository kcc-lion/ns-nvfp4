"""Emulation of a linear layer whose three matrix products take NVFP4 operands.

Recipe of "Pretraining Large Language Models with NVFP4" (arXiv 2509.25149, section 4) and
of the NVFP4BlockScaling recipe of NVIDIA TransformerEngine. With x of shape (tokens, in),
W of shape (out, in) and gy the gradient of the loss w.r.t. the output y:

    Fprop   y  = Q(x) Q2d(W)^T            contracted over the input features
    Dgrad   gx = Qsr(gy) Q2d(W)           contracted over the output features
    Wgrad   gW = Qsr(gy^T H) Q(x^T H)^T   contracted over the tokens

Q rounds to nearest, Qsr rounds stochastically (gradients only). Q2d uses one scale per 16x16
block of the weight, so Fprop and Dgrad see the same quantized weight. H is the random
Hadamard transform: 16x16 blocks along the token dimension, with one fixed random sign
vector for all layers and steps. Each product runs in bf16 on the quantized values (exact in
bf16, see fp4.nvfp4_split), and the two fp32 tensor scales are applied to its output.
"""

import torch
from torch import Tensor

from fp4 import BLOCK, hadamard16, nvfp4_split, rotate_blocks

RHT_SEED = 0  # seed of the fixed random sign vector of the Hadamard transform
# 16x16 random Hadamard matrix, built once at import: creating the generator inside the layer
# would make torch.compile break the graph there and run the backward pass uncompiled
RHT = (torch.randint(0, 2, (BLOCK, 1), generator=torch.Generator().manual_seed(RHT_SEED)) * 2.0 - 1) * hadamard16("cpu")


def scaled_matmul(L: Tensor, R: Tensor, scale: Tensor, dtype) -> Tensor:
    """L @ R for quantized values L, R (run in bf16), times the product of their tensor scales."""
    return ((L.bfloat16() @ R.bfloat16()).float() * scale).to(dtype)


class NVFP4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        xq, x_scale = nvfp4_split(x)
        wq, w_scale = nvfp4_split(weight, block_2d=True)
        wq = wq.bfloat16()
        ctx.save_for_backward(x, wq, w_scale)
        return scaled_matmul(xq, wq.mT, x_scale * w_scale, x.dtype) + bias

    @staticmethod
    def backward(ctx, gy):
        x, wq, w_scale = ctx.saved_tensors
        gq, g_scale = nvfp4_split(gy, stochastic=True)
        gx = scaled_matmul(gq, wq, g_scale * w_scale, gy.dtype)
        # Wgrad: both operands with the tokens as last dimension, rotated by the same matrix
        H = RHT.to(gy.device)
        gq, g_scale = nvfp4_split(rotate_blocks(gy.flatten(0, -2).mT.float(), H), stochastic=True)
        xq, x_scale = nvfp4_split(rotate_blocks(x.flatten(0, -2).mT.float(), H))
        gw = scaled_matmul(gq, xq.mT, g_scale * x_scale, gy.dtype)
        # The bias gradient is formed here, in fp32, and not by autograd outside this function:
        # with the bias added outside, torch.compile (2.10, H100) returned garbage in a few entries
        # of the bf16 token sum that autograd generates for it (RESULTS.md, "NVFP4 model").
        gb = gy.flatten(0, -2).float().sum(dim=0).to(gy.dtype)
        return gx, gw, gb


def nvfp4_linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """x @ weight.T + bias with NVFP4 operands in the forward and in both backward products."""
    return NVFP4Linear.apply(x, weight, bias)
