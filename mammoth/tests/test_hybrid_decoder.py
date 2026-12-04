"""
Hybrid decoder stacks (Qwen3.5): some decoder blocks mix tokens with GatedDeltaNet (linear attention)
instead of self-attention. Whole blocks are checked against transformers' Qwen3_5DecoderLayer, for
both layer types, and model_builder against Qwen3.5's layer pattern. Without the new options nothing
changes.
"""
import pytest
import torch

from mammoth.modules.transformer.block import DecoderBlock
from mammoth.modules.transformer.linear_attention import GatedDeltaNet
from mammoth.modules.transformer.rotary import RotaryEmbedding

DIM, HEADS, KV_HEADS, DIM_HEAD = 64, 4, 2, 32
LINEAR = dict(key_heads=2, value_heads=4, key_dim_head=16, value_dim_head=8, conv_kernel=4, impl="torch")


def qwen_config(layer_types):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        hidden_size=DIM, num_hidden_layers=len(layer_types), layer_types=layer_types, vocab_size=100,
        num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=DIM_HEAD, intermediate_size=224,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, hidden_act="silu", attention_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True},
    )
    config._attn_implementation = "sdpa"
    return config


def randomize(module):
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 4)))
            elif name.endswith("linear_attn.norm.weight"):
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0, 0.1)


def make_block(linear: bool):
    return DecoderBlock(
        dim=DIM, heads=HEADS, dim_head=DIM_HEAD, ff_mult=224 / DIM, norm_eps=1e-6, activation="swiglu",
        kv_heads=KV_HEADS, qk_norm=True, attn_output_gate=True, use_cross_attn=False,
        rotary_emb=RotaryEmbedding(DIM_HEAD, base=1e7, rotary_dim=8),
        linear_attn=LINEAR if linear else None,
    ).eval()


@torch.no_grad()
def copy_layer(block, hf_layer):
    """The weight mapping the Qwen3.5 converter will use. Qwen3.5 RMSNorms are (1 + w)."""
    block.norm1.weight.copy_(hf_layer.input_layernorm.weight + 1.0)
    block.norm3.weight.copy_(hf_layer.post_attention_layernorm.weight + 1.0)
    block.ff.w1.weight.copy_(hf_layer.mlp.gate_proj.weight)
    block.ff.w3.weight.copy_(hf_layer.mlp.up_proj.weight)
    block.ff.w2.weight.copy_(hf_layer.mlp.down_proj.weight)
    if hf_layer.block_type == "linear_attention":
        src, dst = hf_layer.linear_attn, block.linear_attn
        dst.to_qkv.weight.copy_(src.in_proj_qkv.weight)
        dst.to_z.weight.copy_(src.in_proj_z.weight)
        dst.to_beta.weight.copy_(src.in_proj_b.weight)
        dst.to_decay.weight.copy_(src.in_proj_a.weight)
        dst.conv.weight.copy_(src.conv1d.weight)
        dst.dt_bias.copy_(src.dt_bias)
        dst.A_log.copy_(src.A_log)
        dst.out_norm.weight.copy_(src.norm.weight)
        dst.to_out.weight.copy_(src.out_proj.weight)
    else:
        src, dst = hf_layer.self_attn, block.self_attn
        q_and_gate = src.q_proj.weight.view(HEADS, 2, DIM_HEAD, -1)
        dst.to_q.weight.copy_(q_and_gate[:, 0].reshape(HEADS * DIM_HEAD, -1))
        dst.to_gate.weight.copy_(q_and_gate[:, 1].reshape(HEADS * DIM_HEAD, -1))
        dst.to_k.weight.copy_(src.k_proj.weight)
        dst.to_v.weight.copy_(src.v_proj.weight)
        dst.to_out.weight.copy_(src.o_proj.weight)
        dst.q_norm.weight.copy_(src.q_norm.weight + 1.0)
        dst.k_norm.weight.copy_(src.k_norm.weight + 1.0)


# --- blocks against transformers ----------------------------------------------------------------

@pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
def test_block_matches_qwen3_5_decoder_layer(layer_type):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

    torch.manual_seed(0)
    config = qwen_config([layer_type])
    hf_layer = Qwen3_5DecoderLayer(config, layer_idx=0).eval()
    randomize(hf_layer)
    block = make_block(linear=layer_type == "linear_attention")
    copy_layer(block, hf_layer)

    x = torch.randn(2, 70, DIM)
    position_ids = torch.arange(70)[None].expand(2, -1)
    with torch.no_grad():
        want = hf_layer(x, position_embeddings=Qwen3_5TextRotaryEmbedding(config)(x, position_ids))
        got = block(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_linear_block_has_no_self_attention():
    block = make_block(linear=True)
    assert block.self_attn is None
    assert isinstance(block.linear_attn, GatedDeltaNet)
    assert not any(key.startswith("self_attn.") for key in block.state_dict())


def test_linear_block_keeps_cross_attention():
    """Encoder-decoder layout: a DeltaNet block still cross-attends to the encoder."""
    block = DecoderBlock(dim=DIM, heads=HEADS, linear_attn=LINEAR, context_dim=32).eval()
    assert block.cross_attn is not None
    x, context = torch.randn(2, 5, DIM), torch.randn(2, 3, 32)
    with torch.no_grad():
        out = block(x, context=context)
        out_other_context = block(x, context=torch.randn(2, 3, 32))
    assert out.shape == x.shape
    assert not torch.allclose(out, out_other_context), "the encoder output must reach the block"


def test_attention_block_unchanged_by_default():
    block = DecoderBlock(dim=DIM, heads=HEADS)
    assert block.linear_attn is None
    assert not any(key.startswith("linear_attn.") for key in block.state_dict())


# --- model_builder ------------------------------------------------------------------------------

def build_decoder(**opts_overrides):
    from mammoth.distributed.components import Side
    from mammoth.model_builder import build_xcoder
    from mammoth.tests.test_model_builder_gemma3_wiring import VOCABS, _build_tqm, _gemma3_style_opts

    opts = _gemma3_style_opts(num_layers=8, pattern=2)
    opts.dec_sliding_window = -1
    opts.dec_sandwich_norm = False
    opts.dec_ff_activation = "swiglu"
    for key, value in opts_overrides.items():
        setattr(opts, key, value)
    vocabs_dict = {('src', 'a'): VOCABS[('src', 'a')], ('tgt', 'b'): VOCABS[('tgt', 'b')]}
    return build_xcoder(Side.decoder, opts, vocabs_dict, 'cpu', task_queue_manager=_build_tqm(opts))


QWEN_OPTS = dict(
    dec_full_attn_every_n_layers=4, dec_linear_attn_key_heads=2, dec_linear_attn_value_heads=4,
    dec_linear_attn_key_dim_head=8, dec_linear_attn_value_dim_head=8, dec_linear_attn_impl="torch",
)


def test_model_builder_follows_qwen3_5_layer_pattern():
    dec = build_decoder(**QWEN_OPTS)
    blocks = list(dec.get_attention_layers_by_xcoder_id(0, 'bar').blocks)
    # Qwen3.5: full attention on the last layer of every group of 4 (layers 3, 7, ...).
    for i, block in enumerate(blocks):
        if (i + 1) % 4 == 0:
            assert block.self_attn is not None and block.linear_attn is None, i
        else:
            assert block.self_attn is None and block.linear_attn is not None, i
            assert (block.linear_attn.key_heads, block.linear_attn.value_heads) == (2, 4)
            assert (block.linear_attn.key_dim_head, block.linear_attn.value_dim_head) == (8, 8)
            assert block.linear_attn.conv_kernel == 4
            assert block.linear_attn.impl == "torch"


def test_model_builder_hybrid_forward_and_backward():
    from mammoth.tests.test_model_builder_gemma3_wiring import TASK_SPECS, VOCABS

    dec = build_decoder(**QWEN_OPTS)
    active = dec.activate(task_id=TASK_SPECS['dummy_a-b'].corpus_id)
    logits = active(torch.randint(0, 20, (2, 6)), context=torch.randn(2, 3, 32))
    assert logits.shape == (2, 6, len(VOCABS[('tgt', 'b')]))
    logits.square().mean().backward()
    linear = dec.get_attention_layers_by_xcoder_id(0, 'bar').blocks[0].linear_attn
    assert linear.A_log.grad is not None


def test_model_builder_without_option_builds_attention_only():
    dec = build_decoder()
    for block in dec.get_attention_layers_by_xcoder_id(0, 'bar').blocks:
        assert block.self_attn is not None and block.linear_attn is None


def test_model_builder_rejects_sliding_window_with_linear_attention():
    with pytest.raises(ValueError, match="sliding"):
        build_decoder(dec_sliding_window=4, **QWEN_OPTS)


def test_model_builder_requires_linear_attention_sizes():
    with pytest.raises(ValueError, match="dec_linear_attn_key_heads"):
        build_decoder(dec_full_attn_every_n_layers=4)


def test_hybrid_stack_state_dict_round_trip():
    """Checkpoints store each stack's state_dict; a rebuilt hybrid stack must load it exactly."""
    from mammoth.tests.test_model_builder_gemma3_wiring import TASK_SPECS

    torch.manual_seed(0)
    first, second = build_decoder(**QWEN_OPTS), build_decoder(**QWEN_OPTS)
    stack_a = first.get_attention_layers_by_xcoder_id(0, 'bar')
    stack_b = second.get_attention_layers_by_xcoder_id(0, 'bar')
    assert any(key.startswith("blocks.0.linear_attn.") for key in stack_a.state_dict())
    assert any(key.startswith("blocks.3.self_attn.") for key in stack_a.state_dict())
    stack_b.load_state_dict(stack_a.state_dict(), strict=True)
    for name in ("shared_to_logits",):
        getattr(second, name).load_state_dict(getattr(first, name).state_dict())
    second.get_embedding_by_lang('b').load_state_dict(first.get_embedding_by_lang('b').state_dict())

    task_id = TASK_SPECS['dummy_a-b'].corpus_id
    x, context = torch.randint(0, 20, (2, 6)), torch.randn(2, 3, 32)
    with torch.no_grad():
        torch.testing.assert_close(second.activate(task_id=task_id)(x, context=context),
                                   first.activate(task_id=task_id)(x, context=context))
