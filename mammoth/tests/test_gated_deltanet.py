"""
GatedDeltaNet (linear attention of Qwen3.5's `linear_attention` layers), checked against
transformers' Qwen3_5GatedDeltaNet with copied random weights, plus the properties decoding relies on:
processing a sequence at once or piece by piece (carrying the state) gives the same output.

Only the PyTorch implementation runs here (CPU). The `fla` kernels are compared with it on GPU (LUMI).
"""
import warnings

import pytest
import torch

from mammoth.modules.transformer.linear_attention import GatedDeltaNet, select_impl

DIM, KEY_HEADS, VALUE_HEADS, KEY_DIM_HEAD, VALUE_DIM_HEAD = 64, 2, 4, 16, 8


def qwen_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        hidden_size=DIM, num_hidden_layers=1, layer_types=["linear_attention"], vocab_size=100,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128,
        linear_num_key_heads=KEY_HEADS, linear_num_value_heads=VALUE_HEADS,
        linear_key_head_dim=KEY_DIM_HEAD, linear_value_head_dim=VALUE_DIM_HEAD,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, hidden_act="silu",
    )


def copy_from_hf(hf):
    """Weight mapping the Qwen3.5 converter will use."""
    layer = GatedDeltaNet(
        dim=DIM, key_heads=KEY_HEADS, value_heads=VALUE_HEADS, key_dim_head=KEY_DIM_HEAD,
        value_dim_head=VALUE_DIM_HEAD, conv_kernel=4, norm_eps=1e-6, impl="torch",
    )
    with torch.no_grad():
        layer.to_qkv.weight.copy_(hf.in_proj_qkv.weight)
        layer.to_z.weight.copy_(hf.in_proj_z.weight)
        layer.to_beta.weight.copy_(hf.in_proj_b.weight)
        layer.to_decay.weight.copy_(hf.in_proj_a.weight)
        layer.conv.weight.copy_(hf.conv1d.weight)
        layer.dt_bias.copy_(hf.dt_bias)
        layer.A_log.copy_(hf.A_log)
        layer.out_norm.weight.copy_(hf.norm.weight)  # plain w, not (1 + w)
        layer.to_out.weight.copy_(hf.out_proj.weight)
    return layer


@pytest.fixture(scope="module")
def pair():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    torch.manual_seed(0)
    hf = Qwen3_5GatedDeltaNet(qwen_config(), layer_idx=0).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name == "A_log":
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 4)))
            elif name == "norm.weight":
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0, 0.2)
    return hf, copy_from_hf(hf).eval()


# --- against transformers -----------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [1, 7, 64, 130])  # one token, short, exactly one chunk, several + padding
def test_matches_qwen3_5(pair, seq_len):
    hf, layer = pair
    x = torch.randn(2, seq_len, DIM)
    with torch.no_grad():
        want = hf(x)
        got, _ = layer(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_padding_mask_matches_qwen3_5(pair):
    hf, layer = pair
    x = torch.randn(2, 9, DIM)
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[1, :3] = False  # left padding in the second sequence
    with torch.no_grad():
        want = hf(x, attention_mask=mask.long())
        got, _ = layer(x, mask=mask)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


# --- state: all at once == piece by piece -------------------------------------------------------

def test_token_by_token_equals_all_at_once(pair):
    _, layer = pair
    x = torch.randn(2, 11, DIM)
    with torch.no_grad():
        full, full_state = layer(x, return_state=True)
        state, outs = None, []
        for t in range(x.size(1)):
            out, state = layer(x[:, t:t + 1], state=state, return_state=True)
            outs.append(out)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state.recurrent, full_state.recurrent, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state.conv, full_state.conv, rtol=1e-5, atol=1e-5)


def test_prefix_then_steps_equals_all_at_once(pair):
    """Decoding: process a prompt (chunked), then continue one token at a time."""
    _, layer = pair
    x = torch.randn(2, 80, DIM)
    with torch.no_grad():
        full, _ = layer(x)
        prefix, state = layer(x[:, :70], return_state=True)
        middle, state = layer(x[:, 70:75], state=state, return_state=True)  # several tokens with a state
        rest = []
        for t in range(75, 80):
            out, state = layer(x[:, t:t + 1], state=state, return_state=True)
            rest.append(out)
    torch.testing.assert_close(torch.cat([prefix, middle, *rest], dim=1), full, rtol=1e-4, atol=1e-5)


def test_state_shapes(pair):
    _, layer = pair
    _, state = layer(torch.randn(3, 5, DIM), return_state=True)
    conv_channels = 2 * KEY_HEADS * KEY_DIM_HEAD + VALUE_HEADS * VALUE_DIM_HEAD
    assert state.conv.shape == (3, conv_channels, 3)  # kernel 4 -> keeps the last 3 inputs
    assert state.recurrent.shape == (3, VALUE_HEADS, KEY_DIM_HEAD, VALUE_DIM_HEAD)
    assert state.recurrent.dtype == torch.float32


def test_short_input_conv_state_is_left_padded(pair):
    """With fewer tokens than the kernel, the missing older inputs are zeros (as at sequence start)."""
    _, layer = pair
    x = torch.randn(1, 2, DIM)
    with torch.no_grad():
        _, state = layer(x, return_state=True)
    assert torch.equal(state.conv[:, :, 0], torch.zeros_like(state.conv[:, :, 0]))


def test_reorder_state_for_beam_search(pair):
    _, layer = pair
    with torch.no_grad():
        _, state = layer(torch.randn(3, 4, DIM), return_state=True)
    picked = state.index_select(torch.tensor([2, 0, 2]))
    assert torch.equal(picked.recurrent[0], state.recurrent[2])
    assert torch.equal(picked.conv[1], state.conv[0])


# --- training and precision ---------------------------------------------------------------------

def test_backward(pair):
    _, layer = pair
    layer = copy_from_hf(pair[0]).train()
    x = torch.randn(2, 70, DIM, requires_grad=True)
    out, _ = layer(x)
    out.square().mean().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert torch.isfinite(x.grad).all()


def test_bf16_matches_qwen3_5_in_bf16(pair):
    """bf16 rounds differently from fp32 (HF's own bf16 run differs from fp32 by up to ~0.2 here), so
    compare with HF in bf16. The running memory stays fp32 in both."""
    import copy

    hf, _ = pair
    x = torch.randn(2, 40, DIM).to(torch.bfloat16)
    with torch.no_grad():
        want = copy.deepcopy(hf).to(torch.bfloat16)(x)
        got, state = copy_from_hf(hf).to(torch.bfloat16)(x, return_state=True)
    assert got.dtype == torch.bfloat16
    assert state.recurrent.dtype == torch.float32, "the running state stays fp32"
    torch.testing.assert_close(got, want, rtol=0, atol=0)


# --- implementation choice ----------------------------------------------------------------------

def test_auto_uses_fla_on_gpu_when_available():
    assert select_impl("auto", on_gpu=True, fla_available=True) == "fla"


def test_auto_uses_torch_on_cpu_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_impl("auto", on_gpu=False, fla_available=True) == "torch"
        assert select_impl("auto", on_gpu=False, fla_available=False) == "torch"


def test_auto_warns_on_gpu_without_fla():
    with pytest.warns(RuntimeWarning, match="fla"):
        assert select_impl("auto", on_gpu=True, fla_available=False) == "torch"


def test_forced_fla_without_fla_fails():
    with pytest.raises(ImportError, match="fla"):
        select_impl("fla", on_gpu=True, fla_available=False)
    with pytest.raises(ValueError, match="GPU"):
        select_impl("fla", on_gpu=False, fla_available=True)


def test_forced_torch():
    assert select_impl("torch", on_gpu=True, fla_available=True) == "torch"


def test_unknown_impl():
    with pytest.raises(ValueError):
        select_impl("cuda", on_gpu=True, fla_available=True)
