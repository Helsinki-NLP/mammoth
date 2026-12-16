"""Gated DeltaNet: the linear-attention token mixer of Qwen3.5's `linear_attention` layers.

Instead of looking back at every earlier token (attention), each head keeps a running memory, a
[key_dim_head x value_dim_head] matrix, and updates it once per token with the gated delta rule:

    S = exp(g) * S                    decay: forget a little (g <= 0)
    S = S + beta * k (v - k^T S)      write v under key k, correcting what S already stored there
    out = q^T S                       read with the query

Before that, q/k/v pass through a short causal depthwise convolution (kernel 4) + SiLU. The output
goes through an RMSNorm gated by silu(z) and a final projection. Matches
transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet.

Two implementations of the delta rule (`impl`):
- "fla": Triton kernels from flash-linear-attention (`pip install flash-linear-attention`), GPU only.
- "torch": the PyTorch reference (chunked for several tokens, per token for one), any device.
- "auto" (default): "fla" when installed and on GPU, else "torch", warning when that happens on GPU.

Decoding carries a `LinearAttnState` (last conv inputs + running memory) from one call to the next.
"""
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

IMPLS = ("auto", "fla", "torch")


@dataclass
class LinearAttnState:
    conv: Tensor       # (batch, conv_channels, conv_kernel - 1): the last inputs of the convolution
    recurrent: Tensor  # (batch, value_heads, key_dim_head, value_dim_head), >= fp32: the running memory

    def index_select(self, index: Tensor) -> "LinearAttnState":
        """Pick batch rows, e.g. to reorder beams."""
        return LinearAttnState(self.conv.index_select(0, index), self.recurrent.index_select(0, index))


@lru_cache(maxsize=1)
def fla_available() -> bool:
    try:
        import fla.ops.gated_delta_rule  # noqa: F401
    except Exception:
        return False
    return True


def select_impl(impl: str, on_gpu: bool, fla_available: bool) -> str:
    """Which delta-rule implementation to run."""
    if impl not in IMPLS:
        raise ValueError(f"linear attention impl must be one of {IMPLS}, got {impl!r}")
    if impl == "fla":
        if not fla_available:
            raise ImportError("impl='fla' needs flash-linear-attention: pip install flash-linear-attention")
        if not on_gpu:
            raise ValueError("impl='fla' runs on GPU only; use 'torch' or 'auto' on CPU")
        return "fla"
    if impl == "torch":
        return "torch"
    if on_gpu and fla_available:
        return "fla"
    if on_gpu:
        warnings.warn(
            "GatedDeltaNet is running the slow PyTorch delta rule on GPU because the fla kernels are not "
            "available (pip install flash-linear-attention). Expect much slower training.",
            RuntimeWarning, stacklevel=3,
        )
    return "torch"


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """The delta rule runs in at least fp32 (fp32 for bf16/fp16/fp32 models, as in transformers)."""
    return torch.promote_types(dtype, torch.float32)


def _l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _prepare(q, k, v, beta, g):
    """To the compute dtype, (batch, heads, seq, dim); share each q/k head across value heads; normalize q, k."""
    num_k_heads, num_v_heads = k.shape[2], v.shape[2]
    if num_k_heads != num_v_heads:
        q = q.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        k = k.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    dtype = compute_dtype(v.dtype)
    q, k, v, beta, g = [x.transpose(1, 2).to(dtype).contiguous() for x in (q, k, v, beta, g)]
    q = _l2norm(q)
    k = _l2norm(k)
    q = q * q.shape[-1] ** -0.5
    return q, k, v, beta, g


def torch_recurrent_delta_rule(q, k, v, g, beta, initial_state=None):
    """One token at a time. Inputs (batch, seq, heads, dim); returns out (same layout) and the state."""
    out_dtype = q.dtype
    q, k, v, beta, g = _prepare(q, k, v, beta, g)
    batch, heads, seq_len, k_dim = k.shape
    state = (torch.zeros(batch, heads, k_dim, v.shape[-1], dtype=v.dtype, device=v.device)
             if initial_state is None else initial_state.to(v.dtype))
    outs = []
    for t in range(seq_len):
        state = state * g[:, :, t].exp()[..., None, None]
        k_t = k[:, :, t].unsqueeze(-1)
        delta = (v[:, :, t] - (state * k_t).sum(dim=-2)) * beta[:, :, t].unsqueeze(-1)
        state = state + k_t * delta.unsqueeze(-2)
        outs.append((state * q[:, :, t].unsqueeze(-1)).sum(dim=-2))
    out = torch.stack(outs, dim=2)
    return out.transpose(1, 2).contiguous().to(out_dtype), state


def torch_chunk_delta_rule(q, k, v, g, beta, initial_state=None, chunk_size: int = 64):
    """Same result as the recurrent form, computed chunk by chunk with matrix products (faster for long
    sequences). Port of transformers' torch_chunk_gated_delta_rule."""
    out_dtype = q.dtype
    q, k, v, beta, g = _prepare(q, k, v, beta, g)
    batch, heads, seq_len, k_dim = k.shape
    v_dim = v.shape[-1]

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    num_chunks = (seq_len + pad) // chunk_size

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(batch, heads, num_chunks, chunk_size, x.shape[-1])
                            for x in (q, k, k_beta, v_beta)]
    g = g.reshape(batch, heads, num_chunks, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)

    cum_g = g.cumsum(dim=-1)
    pair_decay = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut_system = (k_beta @ k.transpose(-1, -2)) * pair_decay
    intra = (q @ k.transpose(-1, -2)) * pair_decay
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cum_decay = torch.linalg.solve_triangular(
        ut_system, k_beta * cum_g.exp().unsqueeze(-1), upper=False, unitriangular=True)

    state = (torch.zeros(batch, heads, k_dim, v_dim, dtype=v.dtype, device=v.device)
             if initial_state is None else initial_state.to(v.dtype))
    q = q * cum_g.exp().unsqueeze(-1)
    k = k * (cum_g[..., -1:] - cum_g).exp().unsqueeze(-1)
    chunk_decay = cum_g[..., -1].exp()[..., None, None]
    outs = []
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cum_decay[:, :, i] @ state
        outs.append(q[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = torch.stack(outs, dim=2).reshape(batch, heads, -1, v_dim)[:, :, :seq_len]
    return out.transpose(1, 2).contiguous().to(out_dtype), state


def fla_delta_rule(q, k, v, g, beta, initial_state=None):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    fn = fused_recurrent_gated_delta_rule if q.shape[1] == 1 and initial_state is not None else chunk_gated_delta_rule
    out, state = fn(q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=True,
                    use_qk_l2norm_in_kernel=True)
    return out, state.to(torch.float32)


class GatedRMSNorm(nn.Module):
    """w * rmsnorm(x) * silu(gate), computed like Qwen3_5RMSNormGated (plain w, not 1 + w)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        dtype, work = x.dtype, compute_dtype(x.dtype)
        x = x.to(work)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = self.weight * x.to(dtype)
        return (x * F.silu(gate.to(work))).to(dtype)


class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        dim: int,
        key_heads: int,
        value_heads: int,
        key_dim_head: int,
        value_dim_head: int,
        conv_kernel: int = 4,
        norm_eps: float = 1e-6,
        impl: str = "auto",
    ):
        super().__init__()
        if value_heads % key_heads != 0:
            raise ValueError(f"value_heads ({value_heads}) must be a multiple of key_heads ({key_heads})")
        if impl not in IMPLS:
            raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
        self.key_heads, self.value_heads = key_heads, value_heads
        self.key_dim_head, self.value_dim_head = key_dim_head, value_dim_head
        self.key_dim, self.value_dim = key_heads * key_dim_head, value_heads * value_dim_head
        self.conv_kernel = conv_kernel
        self.impl = impl

        conv_channels = 2 * self.key_dim + self.value_dim
        self.to_qkv = nn.Linear(dim, conv_channels, bias=False)
        self.to_z = nn.Linear(dim, self.value_dim, bias=False)       # output gate
        self.to_beta = nn.Linear(dim, value_heads, bias=False)       # write strength
        self.to_decay = nn.Linear(dim, value_heads, bias=False)      # forgetting rate
        self.conv = nn.Conv1d(conv_channels, conv_channels, kernel_size=conv_kernel, groups=conv_channels,
                              bias=False, padding=0)
        self.dt_bias = nn.Parameter(torch.ones(value_heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(value_heads).uniform_(1, 16)))
        self.out_norm = GatedRMSNorm(value_dim_head, eps=norm_eps)
        self.to_out = nn.Linear(self.value_dim, dim, bias=False)

    def _conv(self, x: Tensor, conv_state: Optional[Tensor]) -> tuple[Tensor, Tensor]:
        """Causal depthwise conv + SiLU over (batch, channels, seq); returns output and new conv state."""
        seq_len = x.shape[-1]
        if conv_state is None:
            inp = F.pad(x, (self.conv_kernel - 1, 0))
        else:
            inp = torch.cat([conv_state.to(x.dtype), x], dim=-1)
        out = F.silu(F.conv1d(inp.to(self.conv.weight.dtype), self.conv.weight, groups=x.shape[1]))
        return out[:, :, -seq_len:].to(x.dtype), inp[:, :, -(self.conv_kernel - 1):]

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        state: Optional[LinearAttnState] = None,
        return_state: bool = False,
    ) -> tuple[Tensor, Optional[LinearAttnState]]:
        """x: (batch, seq, dim). mask: (batch, seq), True = real token (padded positions are zeroed
        before the layer). state: carried from the previous call when decoding."""
        if mask is not None:
            x = (x * mask[:, :, None]).to(x.dtype)
        batch, seq_len, _ = x.shape

        mixed, conv_state = self._conv(self.to_qkv(x).transpose(1, 2), None if state is None else state.conv)
        q, k, v = torch.split(mixed.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(batch, seq_len, self.key_heads, self.key_dim_head)
        k = k.reshape(batch, seq_len, self.key_heads, self.key_dim_head)
        v = v.reshape(batch, seq_len, self.value_heads, self.value_dim_head)
        beta = self.to_beta(x).sigmoid()
        work = compute_dtype(x.dtype)
        g = -self.A_log.to(work).exp() * F.softplus(self.to_decay(x).to(work) + self.dt_bias)

        initial = None if state is None else state.recurrent
        impl = select_impl(self.impl, on_gpu=x.is_cuda, fla_available=fla_available())
        if impl == "fla":
            out, recurrent = fla_delta_rule(q, k, v, g, beta, initial)
        elif seq_len == 1 and initial is not None:
            out, recurrent = torch_recurrent_delta_rule(q, k, v, g, beta, initial)
        else:
            out, recurrent = torch_chunk_delta_rule(q, k, v, g, beta, initial)

        z = self.to_z(x).reshape(batch, seq_len, self.value_heads, self.value_dim_head)
        out = self.out_norm(out, z).reshape(batch, seq_len, self.value_dim)
        new_state = LinearAttnState(conv_state, recurrent) if return_state else None
        return self.to_out(out), new_state
