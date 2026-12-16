#!/usr/bin/env python3
"""Convert Hugging Face Qwen3.5 (text model, e.g. Qwen/Qwen3.5-0.8B-Base) into a Mammoth model.

Qwen3.5 is a hybrid decoder: most layers use GatedDeltaNet linear attention, every
``full_attention_interval``-th layer uses gated self-attention with partial RoPE. Only the text model
is converted; the vision tower and the MTP head are not loaded.

Two layouts, as for Gemma3:
- encoder-decoder (default): Qwen3.5 is the decoder, plus a small new encoder whose cross-attention
  output weights are zero, so the model computes exactly what Qwen3.5 computes;
- decoder-only: no encoder, no cross-attention.

Weights are copied module by module. Qwen3.5's RMSNorms are unit-offset ``(1 + w)`` and are loaded as
``w + 1``, except the gated norm inside GatedDeltaNet, which uses ``w``. The tokenizer and its marker
choice are explained in ``tokenizer.py``. Design notes: ``docs/dev/qwen3_5_conversion.md``.

Usage:
    python convert_qwen3_5.py <hf_model_path> <save_path> [--decoder-only] [--dtype fp32]
"""
import argparse
import os
import shutil
from argparse import Namespace

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from mammoth.hf_integration.from_hf.gemma3 import convert_gemma3_decoder_only as gemma3_decoder_only
from mammoth.hf_integration.from_hf.gemma3 import convert_gemma3_native as gemma3_native
from mammoth.hf_integration.from_hf.gemma3.convert_gemma3_native import copy_linear, copy_rmsnorm_unit_offset
from mammoth.hf_integration.from_hf.qwen3_5.tokenizer import prepare_tokenizer
from mammoth.inputters.vocab import HFTokenizerVocab
from mammoth.model_builder import build_model
from mammoth.utils.model_saver import build_model_saver
from mammoth.utils.optimizers import MultipleOptimizer

DEFAULT_LANG = "qwen3_5"
DEFAULT_ENCODER_GROUP = "fake_enc"
DEFAULT_DECODER_GROUP = "qwen3_5_dec"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def get_text_config(hf_model_path):
    config = AutoConfig.from_pretrained(hf_model_path, local_files_only=True)
    return config.text_config if hasattr(config, "text_config") else config


def build_model_opts(config, decoder_only=False, enc_layers=1, enc_model_dim=64, dtype="bf16"):
    """Mammoth model_opts matching Qwen3.5's text model, plus a tiny encoder unless decoder_only."""
    interval = config.full_attention_interval
    expected = [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(config.num_hidden_layers)
    ]
    if list(config.layer_types) != expected:
        raise ValueError(
            f"layer_types {config.layer_types} is not 'full attention every {interval} layers', "
            "the only hybrid pattern Mammoth supports (dec_full_attn_every_n_layers)."
        )
    rope = config.rope_parameters

    opts = Namespace()
    opts.seed = 1
    opts.model_dtype = dtype
    opts.log_model_structure = False
    opts.task_distribution_strategy = "weighted_sampling"

    opts.dec_layers = [config.num_hidden_layers]
    opts.dec_model_dim = config.hidden_size
    opts.dec_heads = config.num_attention_heads
    opts.dec_attn_dim_head = config.head_dim
    opts.dec_attn_kv_heads = config.num_key_value_heads
    opts.dec_attn_dropout = config.attention_dropout
    opts.dec_attn_qk_norm = True
    # transformers' Qwen3_5Attention always gates (q_proj is 2x wide); config.json's attn_output_gate
    # is not a config field there.
    opts.dec_attn_output_gate = True
    opts.dec_norm_eps = config.rms_norm_eps
    opts.dec_sandwich_norm = False
    opts.dec_ff_activation = "swiglu"
    opts.dec_ff_mult = config.intermediate_size / config.hidden_size
    opts.dec_ff_dropout = 0.0
    opts.dec_scaled_embeddings = False
    opts.dec_rotary_dim = int(config.head_dim * rope.get("partial_rotary_factor", 1.0))
    opts.rope_theta = rope["rope_theta"]
    opts.dec_full_attn_every_n_layers = interval
    opts.dec_linear_attn_key_heads = config.linear_num_key_heads
    opts.dec_linear_attn_value_heads = config.linear_num_value_heads
    opts.dec_linear_attn_key_dim_head = config.linear_key_head_dim
    opts.dec_linear_attn_value_dim_head = config.linear_value_head_dim
    opts.dec_linear_attn_conv_kernel = config.linear_conv_kernel_dim

    if decoder_only:
        opts.decoder_only = True
    else:
        # Small encoder; its cross-attention output is zeroed at copy time, so its size doesn't matter.
        opts.enc_layers = [enc_layers]
        opts.enc_model_dim = enc_model_dim
        opts.enc_heads = 8
        opts.enc_ff_mult = 4.0

    opts.rotary_pos_emb = True
    opts.post_emb_norm = False

    opts.param_init = 0.0
    opts.param_init_glorot = True
    opts.attention_bridge = None
    opts.ab_layers = []
    opts.adapters = None
    opts.enable_embeddingless = False
    opts.dropout = [0.0]
    opts.attention_dropout = [config.attention_dropout]

    # Only read by MultipleOptimizer.from_opts when saving; fine-tuning sets its own (reset_optim: all).
    opts.train_from = None
    opts.reset_optim = "all"
    opts.optim = "adamw"
    opts.learning_rate = 0.001
    opts.adam_beta1 = 0.9
    opts.adam_beta2 = 0.999
    opts.weight_decay = 0.0
    opts.max_grad_norm = 1.0
    opts.decay_method = "none"
    opts.learning_rate_decay = 0.5
    opts.start_decay_steps = 50000
    opts.decay_steps = 10000
    opts.adagrad_accumulator_init = 0.0
    opts.gpu_ranks = []
    return opts


@torch.no_grad()
def copy_qwen3_5_weights(hf_model, mammoth_model, decoder_group, lang, bos_id, eos_id):
    hf_layers = hf_model.model.layers
    stack = mammoth_model.decoder.get_attention_layers_by_xcoder_id(0, decoder_group)
    assert len(stack.blocks) == len(hf_layers), f"layer count: mammoth={len(stack.blocks)} hf={len(hf_layers)}"

    for block, hf_layer in zip(stack.blocks, hf_layers):
        copy_rmsnorm_unit_offset(block.norm1, hf_layer.input_layernorm.weight)
        copy_rmsnorm_unit_offset(block.norm3, hf_layer.post_attention_layernorm.weight)

        if hf_layer.block_type == "linear_attention":
            src, dst = hf_layer.linear_attn, block.linear_attn
            assert dst is not None, "Mammoth block has no linear attention where Qwen3.5 has one"
            copy_linear(dst.to_qkv, src.in_proj_qkv)
            copy_linear(dst.to_z, src.in_proj_z)
            copy_linear(dst.to_beta, src.in_proj_b)
            copy_linear(dst.to_decay, src.in_proj_a)
            dst.conv.weight.copy_(src.conv1d.weight.float())
            dst.dt_bias.copy_(src.dt_bias.float())
            dst.A_log.copy_(src.A_log.float())
            dst.out_norm.weight.copy_(src.norm.weight.float())  # plain w, not unit-offset
            copy_linear(dst.to_out, src.out_proj)
        else:
            src, dst = hf_layer.self_attn, block.self_attn
            assert dst is not None, "Mammoth block has no self-attention where Qwen3.5 has one"
            # q_proj packs [query_h, gate_h] per head: rows (heads, 2, head_dim).
            heads, head_dim = dst.heads, dst.dim_head
            q_and_gate = src.q_proj.weight.float().view(heads, 2, head_dim, -1)
            dst.to_q.weight.copy_(q_and_gate[:, 0].reshape(heads * head_dim, -1))
            dst.to_gate.weight.copy_(q_and_gate[:, 1].reshape(heads * head_dim, -1))
            copy_linear(dst.to_k, src.k_proj)
            copy_linear(dst.to_v, src.v_proj)
            copy_linear(dst.to_out, src.o_proj)
            copy_rmsnorm_unit_offset(dst.q_norm, src.q_norm.weight)
            copy_rmsnorm_unit_offset(dst.k_norm, src.k_norm.weight)

        if block.cross_attn is not None:
            # The added encoder must contribute exactly zero.
            block.cross_attn.to_out.weight.zero_()

        copy_linear(block.ff.w1, hf_layer.mlp.gate_proj)
        copy_linear(block.ff.w3, hf_layer.mlp.up_proj)
        copy_linear(block.ff.w2, hf_layer.mlp.down_proj)

    copy_rmsnorm_unit_offset(stack.final_norm, hf_model.model.norm.weight)

    # Input and output embeddings are tied in Qwen3.5; Mammoth keeps two copies (they diverge in
    # fine-tuning). The start marker <s> has no Qwen token: its input row is <|endoftext|>'s, its
    # output row stays Qwen's own (see tokenizer.py).
    hf_emb = hf_model.model.embed_tokens.weight.float()
    token_emb = mammoth_model.decoder.get_embedding_by_lang(lang)
    token_emb.weight.copy_(hf_emb)
    token_emb.weight[bos_id].copy_(hf_emb[eos_id])
    to_logits = mammoth_model.decoder.get_to_logits_by_component((decoder_group,))
    to_logits.weight.copy_(hf_model.lm_head.weight.float())


def save(mammoth_model, model_opts, vocabs_dict, tqm, tokenizer_path, save_path):
    save_dir = os.path.dirname(save_path) or "."
    os.makedirs(save_dir, exist_ok=True)
    shutil.copyfile(tokenizer_path, os.path.join(save_dir, "converted_vocab.json"))
    optimizer = MultipleOptimizer.from_opts(
        model=mammoth_model, opts=model_opts, task_queue_manager=tqm, frame_checkpoint=None,
    )
    model_saver = build_model_saver(
        model_opts=model_opts, opts=Namespace(save_model=save_path, keep_checkpoint=-1), model=mammoth_model,
        vocabs_dict=vocabs_dict, optim=optimizer, task_queue_manager=tqm,
    )
    model_saver.save(step=0, data_state={})


def convert(
    hf_model_path,
    save_path=None,
    decoder_only=False,
    task_id=None,
    encoder_group=DEFAULT_ENCODER_GROUP,
    decoder_group=DEFAULT_DECODER_GROUP,
    src_lang=DEFAULT_LANG,
    tgt_lang=DEFAULT_LANG,
    lang=DEFAULT_LANG,
    enc_layers=1,
    enc_model_dim=64,
    weight=1.0,
    dtype="bf16",
):
    """Convert, and save if ``save_path`` is given. Returns ``(mammoth_model, hf_model, task_queue_manager)``.

    Encoder-decoder layout: ``src_lang``, ``tgt_lang`` (owns the converted weights), ``encoder_group``,
    ``enc_layers``, ``enc_model_dim``; task id defaults to ``<src_lang>-<tgt_lang>``.
    Decoder-only layout: ``lang``; task id defaults to ``<lang>-lm``.
    ``dtype``: "bf16" or "fp32" (use fp32 to compare logits exactly with transformers).
    """
    config = get_text_config(hf_model_path)
    # AutoModelForCausalLM gives Qwen3_5ForCausalLM: the text model only (vision tower and MTP skipped).
    hf_model = AutoModelForCausalLM.from_pretrained(hf_model_path, dtype=DTYPES[dtype], local_files_only=True).eval()

    tokenizer = prepare_tokenizer(hf_model_path, config.vocab_size)
    model_opts = build_model_opts(
        config, decoder_only=decoder_only, enc_layers=enc_layers, enc_model_dim=enc_model_dim, dtype=dtype,
    )
    if decoder_only:
        task_id = task_id or f"{lang}-lm"
        tgt_lang = lang
        vocabs_dict = gemma3_decoder_only.build_vocabs_dict(tokenizer.path, lang)
        tqm = gemma3_decoder_only.build_task_queue_manager(
            model_opts, vocabs_dict, task_id, decoder_group, lang, weight=weight,
        )
    else:
        task_id = task_id or f"{src_lang}-{tgt_lang}"
        vocabs_dict = gemma3_native.build_vocabs_dict(tokenizer.path, src_lang, tgt_lang)
        tqm = gemma3_native.build_task_queue_manager(
            model_opts, vocabs_dict, task_id, encoder_group, decoder_group, src_lang, tgt_lang, weight=weight,
        )

    mammoth_model = build_model(model_opts, model_opts, vocabs_dict, task_queue_manager=tqm, single_task=None)
    copy_qwen3_5_weights(hf_model, mammoth_model, decoder_group, tgt_lang, tokenizer.bos_id, tokenizer.eos_id)
    mammoth_model.eval()

    if save_path is not None:
        save(mammoth_model, model_opts, vocabs_dict, tqm, tokenizer.path, save_path)
    return mammoth_model, hf_model, tqm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hf_model_path")
    parser.add_argument("save_path")
    parser.add_argument("--decoder-only", action="store_true")
    parser.add_argument("--dtype", default="bf16", choices=sorted(DTYPES))
    args = parser.parse_args()
    convert(args.hf_model_path, args.save_path, decoder_only=args.decoder_only, dtype=args.dtype)


if __name__ == "__main__":
    main()
