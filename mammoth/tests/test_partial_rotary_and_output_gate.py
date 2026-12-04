"""
Partial RoPE (rotary_dim < dim_head) and the attention output gate, both needed for Qwen3.5's
full-attention layers, checked against transformers' Qwen3.5 code. Both are off by default: the
default modules must behave and save exactly as before.
"""
import pytest
import torch

from mammoth.modules.transformer.attention import MultiHeadAttention
from mammoth.modules.transformer.rotary import RotaryEmbedding, apply_rotary

torch.manual_seed(0)


def old_rotary(dim_head, base, seq_len):
    """The rotary computation before rotary_dim existed (reference for the default path)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim_head, 2).float() / dim_head))
    freqs = torch.outer(torch.arange(seq_len).float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def old_apply_rotary(q, k, cos, sin):
    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    cos, sin = cos[None, None], sin[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


# --- defaults unchanged -------------------------------------------------------------------------

def test_default_rotary_is_unchanged():
    cos, sin = RotaryEmbedding(32, base=10000)(seq_len=7, device=torch.device("cpu"))
    ref_cos, ref_sin = old_rotary(32, 10000, 7)
    torch.testing.assert_close(cos, ref_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin, ref_sin, rtol=0, atol=0)

    q, k = torch.randn(2, 4, 7, 32), torch.randn(2, 4, 7, 32)
    for got, want in zip(apply_rotary(q, k, cos, sin), old_apply_rotary(q, k, cos, sin)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_default_attention_has_no_new_weights():
    attn = MultiHeadAttention(dim=64, heads=4, causal=True)
    assert set(attn.state_dict()) == {"to_q.weight", "to_k.weight", "to_v.weight", "to_out.weight"}


# --- partial rotary -----------------------------------------------------------------------------

def test_partial_rotary_rotates_only_the_first_dims():
    dim_head, rotary_dim = 32, 8
    cos, sin = RotaryEmbedding(dim_head, base=10000, rotary_dim=rotary_dim)(seq_len=5, device=torch.device("cpu"))
    assert cos.shape == (5, rotary_dim)
    ref_cos, ref_sin = old_rotary(rotary_dim, 10000, 5)
    torch.testing.assert_close(cos, ref_cos, rtol=0, atol=0)

    q, k = torch.randn(1, 2, 5, dim_head), torch.randn(1, 2, 5, dim_head)
    q_out, k_out = apply_rotary(q, k, cos, sin)
    want_q, want_k = old_apply_rotary(q[..., :rotary_dim], k[..., :rotary_dim], ref_cos, ref_sin)
    torch.testing.assert_close(q_out[..., :rotary_dim], want_q)
    torch.testing.assert_close(k_out[..., :rotary_dim], want_k)
    assert torch.equal(q_out[..., rotary_dim:], q[..., rotary_dim:])
    assert torch.equal(k_out[..., rotary_dim:], k[..., rotary_dim:])


def test_partial_rotary_with_offset_matches_slice():
    emb = RotaryEmbedding(32, base=10000, rotary_dim=8)
    full_cos, _ = emb(seq_len=10, device=torch.device("cpu"))
    cos, _ = emb(seq_len=3, device=torch.device("cpu"), offset=4)
    torch.testing.assert_close(cos, full_cos[4:7], rtol=0, atol=0)


def test_rotary_dim_must_fit_the_head():
    with pytest.raises(ValueError):
        RotaryEmbedding(32, rotary_dim=48)
    with pytest.raises(ValueError):
        RotaryEmbedding(32, rotary_dim=7)


# --- against transformers' Qwen3.5 --------------------------------------------------------------

def small_qwen3_5_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        num_hidden_layers=1, layer_types=["full_attention"], intermediate_size=128, vocab_size=100,
        rms_norm_eps=1e-6, attention_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True},
    )
    config._attn_implementation = "sdpa"
    return config


def test_partial_rotary_matches_qwen3_5_for_text_positions():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    config = small_qwen3_5_config()
    x = torch.randn(2, 9, 64)
    position_ids = torch.arange(9)[None].expand(2, -1)
    hf_cos, hf_sin = Qwen3_5TextRotaryEmbedding(config)(x, position_ids)  # mRoPE, text positions

    cos, sin = RotaryEmbedding(32, base=1e7, rotary_dim=8)(seq_len=9, device=torch.device("cpu"))
    torch.testing.assert_close(cos.expand(2, -1, -1), hf_cos.float(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(sin.expand(2, -1, -1), hf_sin.float(), rtol=1e-6, atol=1e-6)


def copy_qwen3_5_attention(hf_attn, heads, dim_head):
    """HF q_proj rows are per head [query_h, gate_h]; Mammoth has separate to_q and to_gate."""
    attn = MultiHeadAttention(
        dim=64, heads=heads, dim_head=dim_head, causal=True, kv_heads=2, qk_norm=True,
        qk_norm_eps=1e-6, output_gate=True,
    )
    with torch.no_grad():
        q_and_gate = hf_attn.q_proj.weight.view(heads, 2, dim_head, -1)
        attn.to_q.weight.copy_(q_and_gate[:, 0].reshape(heads * dim_head, -1))
        attn.to_gate.weight.copy_(q_and_gate[:, 1].reshape(heads * dim_head, -1))
        attn.to_k.weight.copy_(hf_attn.k_proj.weight)
        attn.to_v.weight.copy_(hf_attn.v_proj.weight)
        attn.to_out.weight.copy_(hf_attn.o_proj.weight)
        attn.q_norm.weight.copy_(hf_attn.q_norm.weight + 1.0)  # Qwen3.5 RMSNorm is (1 + w)
        attn.k_norm.weight.copy_(hf_attn.k_norm.weight + 1.0)
    return attn


def test_gated_attention_matches_qwen3_5():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5TextRotaryEmbedding

    config = small_qwen3_5_config()
    hf_attn = Qwen3_5Attention(config, layer_idx=0).eval()
    with torch.no_grad():
        for p in hf_attn.parameters():
            p.normal_(0, 0.2)
    attn = copy_qwen3_5_attention(hf_attn, heads=4, dim_head=32).eval()

    x = torch.randn(2, 9, 64)
    position_ids = torch.arange(9)[None].expand(2, -1)
    hf_rotary = Qwen3_5TextRotaryEmbedding(config)(x, position_ids)
    with torch.no_grad():
        hf_out, _ = hf_attn(x, position_embeddings=hf_rotary, attention_mask=None)
        rotary = RotaryEmbedding(32, base=1e7, rotary_dim=8)(seq_len=9, device=torch.device("cpu"))
        out, _ = attn(x, rotary=rotary)
    torch.testing.assert_close(out, hf_out, rtol=1e-5, atol=1e-5)


def test_output_gate_adds_one_projection():
    attn = MultiHeadAttention(dim=64, heads=4, output_gate=True)
    assert set(attn.state_dict()) == {
        "to_q.weight", "to_k.weight", "to_v.weight", "to_out.weight", "to_gate.weight",
    }
    assert attn.to_gate.weight.shape == attn.to_q.weight.shape


# --- model_builder wiring -----------------------------------------------------------------------

def test_model_builder_wires_rotary_dim_and_output_gate():
    from mammoth.distributed.components import Side
    from mammoth.model_builder import build_xcoder
    from mammoth.tests.test_model_builder_gemma3_wiring import TASK_SPECS, VOCABS, _build_tqm, _gemma3_style_opts

    vocabs_dict = {('src', 'a'): VOCABS[('src', 'a')], ('tgt', 'b'): VOCABS[('tgt', 'b')]}
    task = TASK_SPECS['dummy_a-b']

    # With a sliding window (blocks own their rotary) and without (one rotary per component).
    for sliding_window in (4, -1):
        opts = _gemma3_style_opts(num_layers=2, pattern=2)
        opts.dec_sliding_window = sliding_window
        opts.dec_rotary_dim = 4
        opts.dec_attn_output_gate = True
        dec = build_xcoder(Side.decoder, opts, vocabs_dict, 'cpu', task_queue_manager=_build_tqm(opts))
        for block in dec.get_attention_layers_by_xcoder_id(0, 'bar').blocks:
            assert block.self_attn.output_gate is True
            assert hasattr(block.self_attn, "to_gate")
            assert not hasattr(block.cross_attn, "to_gate"), "only self-attention is gated"
            if block.rotary_emb is not None:
                assert block.rotary_emb.rotary_dim == 4
        if sliding_window < 0:
            rotary = dec.activate(task_id=task.corpus_id)._rotary_emb
            assert rotary.rotary_dim == 4
        logits = dec.activate(task_id=task.corpus_id)(torch.randint(0, 20, (2, 5)), context=torch.randn(2, 3, 32))
        assert logits.shape == (2, 5, len(VOCABS[('tgt', 'b')]))


def test_model_builder_default_has_no_gate_and_full_rotary():
    from mammoth.distributed.components import Side
    from mammoth.model_builder import build_xcoder
    from mammoth.tests.test_model_builder_gemma3_wiring import VOCABS, _build_tqm, _gemma3_style_opts

    vocabs_dict = {('src', 'a'): VOCABS[('src', 'a')], ('tgt', 'b'): VOCABS[('tgt', 'b')]}
    opts = _gemma3_style_opts(num_layers=2, pattern=2)
    dec = build_xcoder(Side.decoder, opts, vocabs_dict, 'cpu', task_queue_manager=_build_tqm(opts))
    for block in dec.get_attention_layers_by_xcoder_id(0, 'bar').blocks:
        assert block.self_attn.output_gate is False
        assert not any("to_gate" in key for key in block.state_dict())
        assert block.rotary_emb.rotary_dim == block.rotary_emb.dim_head
