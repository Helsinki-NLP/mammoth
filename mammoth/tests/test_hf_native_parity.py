"""The HF model must compute exactly what the native training model computes.

Builds a native model with build_xcoder (as training and mammoth_translate do), moves its
components into MammothForConditionalGeneration through config_from_opts and
component_to_hf (as the HF export does), and compares logits. Architecture options that
only one side honours (e.g. the RoPE base) show up here as a logit mismatch.
"""
import pytest
import torch

from mammoth.hf_integration.to_hf.convert_mammoth_to_hf import config_from_opts
from mammoth.hf_integration.to_hf.mammoth_hub import component_to_hf
from mammoth.hf_integration.to_hf.modeling_mammoth import MammothForConditionalGeneration
from mammoth.tests.test_post_emb_norm_scope import VOCABS, _build, _opts


def _native(rope_theta):
    opts = _opts()
    opts.rotary_pos_emb = True
    # opts defaults: the Gemma3 dual-theta options are set, but without a sliding window
    # they must not apply.
    opts.dec_sliding_window = -1
    opts.dec_global_rope_theta = 160_000.0
    opts.dec_local_rope_theta = 10_000.0
    if rope_theta is not None:
        opts.rope_theta = rope_theta
    torch.manual_seed(0)
    model, tqm = _build(opts, ['swe'])
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return opts, model, tqm


def _to_hf(opts, model, tqm):
    hf = MammothForConditionalGeneration(
        config_from_opts(opts, len(VOCABS[('src', 'swe')]), len(VOCABS[('tgt', 'eng')])))
    kinds = {'src_embeddings': 'src_emb', 'tgt_embeddings': 'tgt_emb',
             'encoder_wrapper': 'enc_wrapper', 'decoder_wrapper': 'dec_wrapper'}
    state = {}
    for component in tqm.get_my_distributed_components():
        name = component.get_name()
        sd = component.state_dict(model)
        prefix = next((p for p in kinds if name.startswith(p + '_')), None)
        if prefix is not None:
            state.update(component_to_hf(kinds[prefix], sd))
        else:  # encoder_<stack>_<id> / decoder_<stack>_<id>
            side, stack, _ = name.split('_', 2)
            state.update(component_to_hf(f'{side[:3]}_stack', sd, stack=int(stack)))
    missing, unexpected = hf.load_state_dict(state, strict=False)
    assert not unexpected and all('rotary' in k for k in missing), (missing, unexpected)
    return hf.eval()


@pytest.mark.parametrize('rope_theta', [None, 50_000.0])
def test_hf_logits_equal_native(rope_theta):
    opts, model, tqm = _native(rope_theta)
    hf = _to_hf(opts, model, tqm)
    assert hf.config.rope_theta == (rope_theta or 10_000.0)

    src = torch.tensor([[2, 5, 6, 7, 8, 3, 1], [2, 9, 10, 11, 3, 1, 1]])
    mask = src.ne(1)
    tgt = torch.tensor([[2, 5, 6, 7, 8], [2, 9, 10, 11, 12]])
    with torch.no_grad():
        enc_out = model.encoder.activate('swe-eng')(x=src, mask=mask, return_embeddings=True)
        native = model.decoder.activate('swe-eng')(tgt, context=enc_out, context_mask=mask)
        if isinstance(native, tuple):
            native = native[0]
        ours = hf(input_ids=src, attention_mask=mask.long(), decoder_input_ids=tgt, use_cache=False).logits
    torch.testing.assert_close(ours, native, rtol=0, atol=1e-5)
