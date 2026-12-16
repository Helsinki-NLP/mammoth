"""Cached decoding with hybrid decoders (Qwen3.5: GatedDeltaNet layers mixed with attention layers).

Same checks as test_translator_kv_cache.py, for stacks whose first layer is a linear-attention layer:
- the wrapper's incremental (cached) logits equal a full forward pass, also after a multi-token prefix
- KVCache carries each linear layer's state, reorders it with the beams, and finds the position count
  from an attention layer (layer 0 has no K/V)
- greedy and beam search give the same output with and without the cache
"""
import unittest

import torch
import torch.nn as nn

from mammoth.modules.transformer import (
    DecoderBlock, KVCache, NativeTransformerWrapper, RotaryEmbedding, TransformerStack,
)
from mammoth.modules.transformer.linear_attention import GatedDeltaNet, LinearAttnState
from mammoth.tests.test_translator_kv_cache import BOS, EOS, PAD, UNK, _ScorerStub
from mammoth.translate.beam_search import BeamSearch
from mammoth.translate.greedy_search import GreedySearch
from mammoth.translate.translator import run_decode_loop

VOCAB, DIM, HEADS, DIM_HEAD = 24, 32, 4, 8
LINEAR = dict(key_heads=2, value_heads=4, key_dim_head=8, value_dim_head=8, impl="torch")


def _block(linear: bool) -> DecoderBlock:
    return DecoderBlock(DIM, HEADS, dim_head=DIM_HEAD, ff_mult=2, kv_heads=2, qk_norm=True,
                        attn_output_gate=True, linear_attn=LINEAR if linear else None)


def _build_decoder(layer_types=(("linear", "attention"), ("linear", "attention")), seed=0):
    """Random float64 hybrid decoder: several stacks, wrapper-level partial rotary."""
    torch.manual_seed(seed)
    stacks = []
    for i, types in enumerate(layer_types):
        blocks = nn.ModuleList([_block(t == "linear") for t in types])
        stacks.append(TransformerStack(blocks, nn.RMSNorm(DIM) if i == len(layer_types) - 1 else None,
                                       DIM, i, f"dec_{i}"))
    token_emb = nn.Embedding(VOCAB, DIM)
    to_logits = nn.Linear(DIM, VOCAB, bias=False)
    nn.init.normal_(token_emb.weight, std=2.0)
    nn.init.normal_(to_logits.weight, std=1.0)
    wrapper = NativeTransformerWrapper(
        token_emb=token_emb, post_emb_norm=nn.RMSNorm(DIM), stacks=stacks,
        rotary_emb=RotaryEmbedding(DIM_HEAD, rotary_dim=4), to_logits=to_logits,
    )
    holder = nn.ModuleList([token_emb, to_logits, wrapper._post_emb_norm, *stacks])
    object.__setattr__(wrapper, "_holder", holder)
    holder.double().eval()
    wrapper.eval()
    return wrapper


def _inputs(batch=3, src_len=7, steps=9):
    ctx = torch.randn(batch, src_len, DIM, dtype=torch.float64)
    ctx_mask = torch.ones(batch, src_len, dtype=torch.bool)
    return ctx, ctx_mask, torch.randint(4, VOCAB, (batch, steps))


class TestHybridIncrementalDecoding(unittest.TestCase):
    def test_cached_incremental_logits_match_full_forward(self):
        dec = _build_decoder()
        ctx, ctx_mask, ids = _inputs()
        with torch.no_grad():
            full = dec(ids, context=ctx, context_mask=ctx_mask)
            cache = dec.new_kv_cache()
            for t in range(ids.size(1)):
                step_logits, cache = dec(ids[:, t:t + 1], context=ctx, context_mask=ctx_mask,
                                         return_intermediates=True, cache=cache)
                torch.testing.assert_close(step_logits[:, 0], full[:, t], atol=1e-9, rtol=1e-9)
        types = [isinstance(b.linear_attn, GatedDeltaNet) for s in dec._stacks for b in s.blocks]
        for layer, is_linear in zip(cache.layers, types):
            if is_linear:
                self.assertIsInstance(layer.linear, LinearAttnState)
                self.assertIsNone(layer.self_k)
            else:
                self.assertIsNone(layer.linear)
                self.assertEqual(layer.self_k.size(2), ids.size(1))

    def test_prefix_then_steps_match_full_forward(self):
        """A target prefix is fed as several tokens at once, then decoding continues token by token."""
        dec = _build_decoder()
        ctx, ctx_mask, ids = _inputs(steps=8)
        with torch.no_grad():
            full = dec(ids, context=ctx, context_mask=ctx_mask)
            cache = dec.new_kv_cache()
            prefix_logits, cache = dec(ids[:, :5], context=ctx, context_mask=ctx_mask,
                                       return_intermediates=True, cache=cache)
            torch.testing.assert_close(prefix_logits, full[:, :5], atol=1e-9, rtol=1e-9)
            for t in range(5, 8):
                step_logits, cache = dec(ids[:, t:t + 1], context=ctx, context_mask=ctx_mask,
                                         return_intermediates=True, cache=cache)
                torch.testing.assert_close(step_logits[:, 0], full[:, t], atol=1e-9, rtol=1e-9)


class TestKVCacheWithLinearLayers(unittest.TestCase):
    def _filled_cache(self, batch=3, steps=4):
        dec = _build_decoder()
        ctx, ctx_mask, ids = _inputs(batch=batch, steps=steps)
        with torch.no_grad():
            _, cache = dec(ids, context=ctx, context_mask=ctx_mask, return_intermediates=True,
                           cache=dec.new_kv_cache())
        return cache

    def test_past_len_skips_linear_layers(self):
        cache = self._filled_cache(steps=4)
        self.assertIsNone(cache.layers[0].self_k)
        self.assertEqual(cache.past_len, 4)
        self.assertEqual(KVCache(3).past_len, 0)

    def test_batch_size_from_linear_state(self):
        cache = KVCache(1)
        cache.layers[0].linear = LinearAttnState(torch.zeros(5, 3, 2), torch.zeros(5, 2, 4, 4))
        self.assertEqual(cache.batch_size, 5)

    def test_reorder_beams_reorders_linear_state(self):
        cache = self._filled_cache(batch=3)
        before = cache.layers[0].linear
        index = torch.tensor([2, 2, 0])
        cache.reorder_beams(index, reorder_cross=False)
        after = cache.layers[0].linear
        self.assertTrue(torch.equal(after.recurrent, before.recurrent[index]))
        self.assertTrue(torch.equal(after.conv, before.conv[index]))


def _run_search(strategy_name, use_kv_cache, beam_size=1, batch_size=4, seed=0):
    dec = _build_decoder(seed=seed)
    torch.manual_seed(100 + seed)
    enc = torch.randn(batch_size, 6, DIM, dtype=torch.float64)
    mask = torch.ones(batch_size, 6, dtype=torch.bool)
    common = dict(
        pad=PAD, bos=BOS, eos=EOS, unk=UNK, batch_size=batch_size, global_scorer=_ScorerStub(),
        min_length=0, max_length=14, block_ngram_repeat=0, exclusion_tokens=set(), ban_unk_token=False,
        device=torch.device("cpu"),
    )
    if strategy_name == "greedy":
        strat = GreedySearch(sampling_temp=1.0, keep_topk=1, keep_topp=0, beam_size=1, **common)
    else:
        strat = BeamSearch(beam_size=beam_size, n_best=2, stepwise_penalty=False, ratio=0.0,
                           dtype=torch.float64, **common)
    strat.initialize(encoder_output=enc, src_mask=mask)
    with torch.no_grad():
        run_decode_loop(dec, strat, use_kv_cache=use_kv_cache)
    return strat


class TestHybridCachedSearchMatchesUncached(unittest.TestCase):
    def _assert_same(self, a, b):
        self.assertEqual(len(a.predictions), len(b.predictions))
        for pa, pb, sa, sb in zip(a.predictions, b.predictions, a.scores, b.scores):
            self.assertEqual(len(pa), len(pb))
            for x, y in zip(pa, pb):
                self.assertTrue(torch.equal(x, y), f"{x.tolist()} != {y.tolist()}")
            for x, y in zip(sa, sb):
                torch.testing.assert_close(torch.as_tensor(x), torch.as_tensor(y), atol=1e-8, rtol=1e-8)

    def test_greedy(self):
        for seed in range(3):
            self._assert_same(_run_search("greedy", False, seed=seed), _run_search("greedy", True, seed=seed))

    def test_beam(self):
        for beam_size in (2, 4):
            for seed in range(3):
                self._assert_same(_run_search("beam", False, beam_size=beam_size, seed=seed),
                                  _run_search("beam", True, beam_size=beam_size, seed=seed))

    def test_sentences_finish_at_different_steps(self):
        lengths = set()
        for seed in range(3):
            strat = _run_search("beam", use_kv_cache=True, beam_size=3, seed=seed)
            lengths |= {len(p[0]) for p in strat.predictions}
        self.assertGreater(len(lengths), 1)


class TestLinearAttentionPrecision(unittest.TestCase):
    def test_float64_input_is_computed_in_float64(self):
        layer = GatedDeltaNet(DIM, **LINEAR).double()
        _, state = layer(torch.randn(2, 5, DIM, dtype=torch.float64), return_state=True)
        self.assertEqual(state.recurrent.dtype, torch.float64)

    def test_bf16_input_state_is_float32(self):
        layer = GatedDeltaNet(DIM, **LINEAR).to(torch.bfloat16)
        _, state = layer(torch.randn(2, 5, DIM, dtype=torch.bfloat16), return_state=True)
        self.assertEqual(state.recurrent.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
