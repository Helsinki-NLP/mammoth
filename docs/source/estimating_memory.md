# Estimating GPU Memory

`batch_size` decides how much GPU memory training uses, and the only sure way to find the largest value that fits is to try it and see whether it runs out of memory. `memory_profiler` gives you a good starting point without trying. It reads a training config, estimates how much memory the busiest GPU needs, and suggests the largest `batch_size` that should fit. It only does arithmetic on the config, so it needs no GPU and no data, and finishes in seconds.

```bash
python -m mammoth.scripts.memory_profiler config.yaml 64
```

The second argument is the memory of **one** GPU in GB: 64 for one MI250X GCD on LUMI, 96 for a GH200 on Roihu.

## How the estimate works

Think of the GPU as a suitcase. Some things always go in, whatever the trip: the model weights and the optimizer state. What is left is space for the batch, and every token in the batch takes the same amount of it. The profiler measures both parts and divides.

1. **The busiest GPU.** In MAMMOTH, each GPU holds only the components its tasks use. The profiler reads `node_gpu`, `enc_sharing_group` and `dec_sharing_group` from the `tasks` section, and finds the GPU with the most encoders, decoders and embeddings. All the numbers below are for that GPU.
2. **Fixed cost.** Parameters of those components times the bytes each parameter needs with its gradient and optimizer state (8 bytes for bf16/fp16 with Adam, 16 for fp32 with Adam). MAMMOTH trains a bf16 model fully in bf16, without an fp32 copy of the weights, so the Adam state is bf16 too. The dtype is `model_dtype` in the config (`bf16` if unset, the training default).
3. **Cost per token.** The activations stored for the backward pass in every encoder and decoder layer, plus the output logits, which grow with the vocabulary size.
4. **Budget.** Only 80% of the GPU counts as usable, and the total is multiplied by 1.5 for allocator fragmentation and communication buffers. The 1.5 was measured on LUMI MI250X, where it matched real out-of-memory errors.

## Reading the report

The report for the 21-language, 5-node config from [Training MAMMOTH 101](examples/train_mammoth_101.md), `europarl_21langs_5nodes.yaml`, ends like this (64 GB GPU, bf16, 210,000-token vocabulary):

```text
──────────────────────────────────────────────────────────────
  GPU Memory Budget
──────────────────────────────────────────────────────────────
  GPU total            : 64 GB
  Usable (80% headroom) : 51.2 GB
  Allocator overhead   : ×1.50  (fragmentation + NCCL/RCCL buffers + DDP buckets, empirical on LUMI)
  Safe active budget   : 34.1 GB
  Weight + opt         : 5.46 GB
  Available for acts   : 28.67 GB

──────────────────────────────────────────────────────────────
  Batch Size Table  (per-forward-pass, seq_length=200)
──────────────────────────────────────────────────────────────
    batch_size    Seqs    Act (GB)   Peak* (GB)  Status
  ────────────  ──────  ──────────  ───────────  ──────
         5,000      25        6.45        17.87  likely OK
  ...
        17,000      85       21.93        41.09  likely OK
        20,000     100       25.80        46.89  likely OK
        23,000     115       29.67        52.70  may OOM

  * Peak = (weight+opt + activation) × 1.50 overhead

  Suggested batch_size : ~22,225 tokens  (111 seqs × 200)  [rough estimate]
  Est. grad batch      : ~444,500 tokens  (× accum 1 × 20 GPUs)

──────────────────────────────────────────────────────────────
  Config Validation
──────────────────────────────────────────────────────────────
  batch_size=4096 tokens  (per forward pass per GPU)
  accum_count=1  (gradient accumulation steps, no memory impact)
  → forward-pass tokens : 4,096  (20 seqs)
  Active memory (est.)  : 10.75 GB
  Peak incl. overhead   : 16.12 GB  →  likely OK
  GPU utilization       : 25.2%  (comfortable)
```

- **Batch Size Table**: the estimated peak memory for increasing `batch_size` values, until one may not fit.
- **Suggested batch_size**: the largest batch (in tokens, per GPU) that fits the budget.
- **Est. grad batch**: how many tokens one optimizer step sees, over all GPUs and accumulation steps.
- **Config Validation**: the estimate for the `batch_size` currently in the config. Here 4096 tokens use only about 25% of the GPU.

Treat the suggestion as an upper bound. Set `batch_size` a little below it (here, for example, `20000`) and watch the memory use in the first steps of training.

## Things to keep in mind

- `batch_size` is per GPU and per forward pass (with `batch_type: tokens`). `accum_count` adds forward passes before each optimizer step but does not change memory.
- The vocabulary size is read from the tokenizer files in `src_vocab` / `tgt_vocab`, so run the profiler from the directory where those paths exist. If it cannot read them, it assumes 32,000. A larger vocabulary makes the output layer bigger and the suggested batch smaller.
- The sequence length is the larger of `src_seq_length_max` and `tgt_seq_length_max` from the config (200 if unset, the `filtertoolong` default), shown as `seq_length` in the table title. It only converts tokens to sentences in the `Seqs` column, and adds a small attention term per token. To choose these limits, see [Choosing Sequence Lengths](choosing_sequence_lengths.md).
- The FFN size follows `ff_activation` and `ff_mult` like training does: if `ff_mult` is unset it is 2.67 for `swiglu` (the default) and 4.0 for `gelu`. The output layer (`to_logits`) is always counted separately from the target embedding, because MAMMOTH does not tie them. With `share_encoder_decoder_embeddings: true`, a target language that is also a source language on the same GPU reuses the source embedding and is not counted again.
- Attention is assumed to run as a fused kernel (flash or memory-efficient), which does not store the attention matrix. If your GPU falls back to the plain math kernel, add `--no_fused_attn`.
- The estimate is per token and does not model padding. Long sentences next to short ones in the same batch use more memory than the estimate.
- A bigger batch changes the training dynamics, so the learning rate and warmup may need adjusting. See [Training tips](training_tips.md).

## Options

| Option | Effect |
|---|---|
| `config` | The training YAML (positional). |
| `gpu_memory_gb` | Memory of one GPU in GB (positional). |
| `--vocab_size N` | Use this vocabulary size instead of reading the tokenizer files. |
| `--no_fused_attn` | Also count the attention matrix, for when attention does not run as a fused kernel. |
| `--headroom F` | Fraction of GPU memory treated as usable (default `0.80`). |
| `--allocator_overhead F` | Multiplier for allocator and communication overhead (default `1.50`). |
