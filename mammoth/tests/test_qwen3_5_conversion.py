"""
Qwen3.5 -> Mammoth conversion (from_hf/qwen3_5/convert_qwen3_5.py).

The fast tests check the model options derived from a config. The end-to-end tests convert the real
Qwen3.5-0.8B-Base and compare logits with transformers in fp32 for both layouts; they are skipped when
the checkpoint is not available locally.
"""
import os

import pytest
import torch

from mammoth.hf_integration.from_hf.qwen3_5 import convert_qwen3_5 as qwen

HF_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../hf_models/qwen3_5_0_8b_base")
)
HAS_QWEN = os.path.exists(os.path.join(HF_MODEL_PATH, "model.safetensors-00001-of-00001.safetensors"))
needs_qwen = pytest.mark.skipif(not HAS_QWEN, reason=f"Qwen3.5-0.8B-Base checkpoint not found at {HF_MODEL_PATH}")

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Das ist ein kurzer Satz Nummer 1.",
    "日本語の文章も正しく変換されるはずです。",
]


def small_config(layer_types, **overrides):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    kwargs = dict(
        hidden_size=64, num_hidden_layers=len(layer_types), layer_types=layer_types, vocab_size=100,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, intermediate_size=224,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, full_attention_interval=4,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True},
    )
    kwargs.update(overrides)
    return Qwen3_5TextConfig(**kwargs)


# --- model options (fast) -----------------------------------------------------------------------

QWEN_PATTERN = ["linear_attention"] * 3 + ["full_attention"]


def test_model_opts_follow_config():
    opts = qwen.build_model_opts(small_config(QWEN_PATTERN * 2), dtype="fp32")
    assert opts.dec_layers == [8]
    assert (opts.dec_model_dim, opts.dec_heads, opts.dec_attn_kv_heads, opts.dec_attn_dim_head) == (64, 4, 2, 32)
    assert opts.dec_ff_activation == "swiglu" and opts.dec_ff_mult == 224 / 64
    assert opts.dec_norm_eps == 1e-6 and opts.dec_attn_qk_norm and opts.dec_attn_output_gate
    assert opts.rope_theta == 1e7 and opts.dec_rotary_dim == 8  # 0.25 * 32
    assert opts.dec_full_attn_every_n_layers == 4
    assert (opts.dec_linear_attn_key_heads, opts.dec_linear_attn_value_heads) == (2, 4)
    assert (opts.dec_linear_attn_key_dim_head, opts.dec_linear_attn_value_dim_head) == (16, 8)
    assert opts.dec_linear_attn_conv_kernel == 4
    assert not opts.dec_sandwich_norm and not opts.dec_scaled_embeddings and not opts.post_emb_norm
    assert not getattr(opts, "decoder_only", False) and opts.enc_layers == [1]


def test_model_opts_decoder_only():
    opts = qwen.build_model_opts(small_config(QWEN_PATTERN), decoder_only=True)
    assert opts.decoder_only is True
    assert not hasattr(opts, "enc_layers")


def test_layer_pattern_mammoth_cannot_express_is_rejected():
    layer_types = ["full_attention", "linear_attention", "linear_attention", "linear_attention"]
    with pytest.raises(ValueError, match="layer_types"):
        qwen.build_model_opts(small_config(layer_types))


# --- end to end (real Qwen3.5-0.8B-Base) --------------------------------------------------------

@pytest.fixture(scope="module", params=[False, True], ids=["encoder_decoder", "decoder_only"])
def converted(request):
    mammoth_model, hf_model, tqm = qwen.convert(HF_MODEL_PATH, None, decoder_only=request.param, dtype="fp32")
    return request.param, mammoth_model.eval(), hf_model.eval(), tqm


def mammoth_logits(converted, ids):
    decoder_only, mammoth_model, _, tqm = converted
    metadata = tqm.get_my_tasks()[0].get_serializable_metadata()
    if decoder_only:
        src, src_mask = None, None
    else:
        # The added encoder's output is irrelevant: its cross-attention output weights are zero.
        src, src_mask = torch.randint(0, 100, (1, 4)), torch.ones(1, 4).bool()
    logits, _ = mammoth_model(src, ids, src_mask, metadata=metadata)
    return logits


@needs_qwen
@pytest.mark.parametrize("text", TEXTS)
@torch.no_grad()
def test_logits_match_hf_exactly(converted, text):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
    ids = tok(text, return_tensors="pt")["input_ids"]
    hf_logits = converted[2](input_ids=ids).logits
    got = mammoth_logits(converted, ids)
    assert got.shape == hf_logits.shape
    torch.testing.assert_close(got, hf_logits, atol=1e-4, rtol=1e-4)


@needs_qwen
def test_layer_types_match_hf(converted):
    _, mammoth_model, hf_model, tqm = converted
    decoder_group = tqm.get_my_tasks()[0].decoder_id[0]
    stack = mammoth_model.decoder.get_attention_layers_by_xcoder_id(0, decoder_group)
    got = ["linear_attention" if block.linear_attn is not None else "full_attention" for block in stack.blocks]
    assert got == list(hf_model.config.layer_types)


@needs_qwen
@torch.no_grad()
def test_start_marker_embedding_is_endoftext(converted):
    """<s> (an unused row) starts each sentence the way Qwen saw documents start: after <|endoftext|>."""
    _, mammoth_model, hf_model, tqm = converted
    task = tqm.get_my_tasks()[0]
    vocab = task.tgt_vocab
    bos, eos = vocab["<s>"], vocab["</s>"]
    assert eos == 248044
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
    assert bos not in set(hf_tok.get_vocab().values()), "<s> must use a row no Qwen token uses"
    assert len(vocab) == hf_model.config.vocab_size

    emb = mammoth_model.decoder.get_embedding_by_lang(task.tgt_lang).weight
    hf_emb = hf_model.model.embed_tokens.weight
    torch.testing.assert_close(emb[bos], hf_emb[eos], rtol=0, atol=0)
    others = torch.ones(len(emb), dtype=torch.bool)
    others[bos] = False
    torch.testing.assert_close(emb[others], hf_emb[others], rtol=0, atol=0)

    # Output side unchanged: the model doesn't predict <s> more than Qwen predicts that unused row.
    to_logits = mammoth_model.decoder.get_to_logits_by_component(tuple(task.decoder_id)).weight
    torch.testing.assert_close(to_logits, hf_model.lm_head.weight, rtol=0, atol=0)
    assert to_logits.data_ptr() != emb.data_ptr()


@needs_qwen
@torch.no_grad()
def test_saved_checkpoint_reloads_to_the_same_model(tmp_path):
    """train_from / translation rebuild the model from the options saved in the frame, then load the
    weights. Partial RoPE leaves no trace in the weight names, so a lost option would load "fine" and
    compute something else: compare logits, not just keys."""
    from mammoth.hf_integration.from_hf.gemma3 import convert_gemma3_decoder_only as task_setup
    from mammoth.model_builder import build_model
    from mammoth.utils.model_saver import load_frame_checkpoint, load_parameters_from_checkpoint
    from mammoth.utils.parse import ArgumentParser

    save_path = str(tmp_path / "qwen")
    model, _, tqm = qwen.convert(HF_MODEL_PATH, save_path, decoder_only=True, dtype="bf16")
    assert os.path.exists(tmp_path / "converted_vocab.json")

    frame, frame_path = load_frame_checkpoint(save_path + "_step_0_frame.pt")
    model_opts = ArgumentParser.checkpoint_model_opts(frame["opts"])
    task = tqm.get_my_tasks()[0]
    vocabs_dict = {key: frame["vocab"][key] for key in (("src", task.src_lang), ("tgt", task.tgt_lang))}
    reload_tqm = task_setup.build_task_queue_manager(
        model_opts, vocabs_dict, task.corpus_id, task.decoder_id[0], task.tgt_lang,
    )
    reloaded = build_model(model_opts, model_opts, vocabs_dict, task_queue_manager=reload_tqm, single_task=None)
    load_parameters_from_checkpoint(frame_path, reloaded, optim=None, task_queue_manager=reload_tqm, reset_optim=True)

    ids = torch.tensor([[248044, 785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13]])
    metadata = task.get_serializable_metadata()
    want, _ = model(None, ids, None, metadata=metadata)
    got, _ = reloaded.eval()(None, ids, None, metadata=metadata)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@needs_qwen
def test_task_layout(converted):
    decoder_only, mammoth_model, _, tqm = converted
    task = tqm.get_my_tasks()[0]
    assert task.decoder_id == ["qwen3_5_dec"]
    if decoder_only:
        assert mammoth_model.encoder is None
        assert task.corpus_id == "qwen3_5-lm"
    else:
        assert task.encoder_id == ["fake_enc"]
        assert task.corpus_id == "qwen3_5-qwen3_5"
