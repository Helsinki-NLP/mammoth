"""Causal self-attention with a KV cache: several new tokens at once must stay causal.

Checked for the training module and the copy shipped inside HF artifacts.
"""
import pytest
import torch

from mammoth.hf_integration.to_hf import native_transformer
from mammoth.modules.transformer import attention, cache


@pytest.fixture(params=[(attention, cache), (native_transformer, native_transformer)], ids=["modules", "vendored"])
def attn(request):
    attn_mod, cache_mod = request.param
    torch.manual_seed(0)
    return attn_mod.MultiHeadAttention(16, 2, causal=True).eval(), cache_mod.LayerCache


@torch.no_grad()
def test_multi_token_with_cache_matches_uncached(attn):
    mha, LayerCache = attn
    x = torch.randn(2, 6, 16)
    reference, _ = mha(x)
    full, _ = mha(x, cache=LayerCache())
    torch.testing.assert_close(full, reference)
    # Chunked: 4 tokens, then 2 more against the cached 4 (needs the bottom-right mask).
    c = LayerCache()
    first, _ = mha(x[:, :4], cache=c)
    second, _ = mha(x[:, 4:], cache=c)
    torch.testing.assert_close(torch.cat([first, second], dim=1), reference)
