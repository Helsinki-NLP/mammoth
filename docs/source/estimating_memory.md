# Estimating GPU Memory

`batch_size` decides how much GPU memory training uses, and the only sure way to find the largest value that fits is to try it and see whether it runs out of memory. `memory_profiler` gives you a good starting point without trying. It reads a training config, estimates how much memory the busiest GPU needs, and suggests the largest `batch_size` that should fit. It only does arithmetic on the config, so it needs no GPU and no data, and finishes in seconds.

```bash
python -m mammoth.scripts.memory_profiler config.yaml 64
```

The second argument is the memory of **one** GPU in GB: 64 for one MI250X GCD on LUMI, 96 for a GH200 on Roihu.

## How the estimate works

Think of the GPU as a suitcase. Some things always go in, whatever the trip: the model weights and the optimizer state. What is left is space for the batch, and every token in the batch takes the same amount of it. The profiler measures both parts and divides.

1. **The busiest GPU.** In MAMMOTH, each GPU holds only the components its tasks use. The profiler reads `node_gpu`, `enc_sharing_group` and `dec_sharing_group` from the `tasks` section, and finds the GPU with the most encoders, decoders and embeddings. All the numbers below are for that GPU.
2. **Fixed cost.** Parameters of those components times the bytes each parameter needs with its gradient and optimizer state (16 bytes for fp32 with Adam, 18 for bf16/fp16 with Adam).
3. **Cost per token.** The activations stored for the backward pass in every encoder and decoder layer, plus the output logits, which grow with the vocabulary size.
4. **Budget.** Only 80% of the GPU counts as usable, and the total is multiplied by 1.5 for allocator fragmentation and communication buffers. The 1.5 was measured on LUMI MI250X, where it matched real out-of-memory errors.

## Reading the report

The report for the 21-language, 5-node config from [Training MAMMOTH 101](examples/train_mammoth_101.md) ends like this (64 GB GPU):

```text
──────────────────────────────────────────────────────────────
  GPU Memory Budget
──────────────────────────────────────────────────────────────
  GPU total            : 64 GB
  Usable (80% headroom) : 51.2 GB
  Allocator overhead   : ×1.50  (fragmentation + NCCL/RCCL buffers + DDP buckets, empirical on LUMI)
  Safe active budget   : 34.1 GB
  Weight + opt         : 2.29 GB
  Available for acts   : 31.84 GB

──────────────────────────────────────────────────────────────
  Batch Size Table  (per-forward-pass, seq_length=256)
──────────────────────────────────────────────────────────────
    batch_size    Seqs    Act (GB)   Peak* (GB)  Status
  ────────────  ──────  ──────────  ───────────  ──────
         5,000      19        5.88        12.26  likely OK
  ...
        23,000      89       27.07        44.04  likely OK
        26,000     101       30.60        49.33  likely OK
        29,000     113       34.13        54.63  may OOM

  * Peak = (weight+opt + activation) × 1.50 overhead

  Suggested batch_size : ~27,058 tokens  (105 seqs × 256)  [rough estimate]
  Est. grad batch      : ~541,160 tokens  (× accum 1 × 20 GPUs)

──────────────────────────────────────────────────────────────
  Config Validation
──────────────────────────────────────────────────────────────
  batch_size=4096 tokens  (per forward pass per GPU)
  accum_count=1  (gradient accumulation steps, no memory impact)
  → forward-pass tokens : 4,096  (16 seqs)
  Active memory (est.)  : 7.11 GB
  Peak incl. overhead   : 10.67 GB  →  likely OK
  GPU utilization       : 16.7%  (comfortable)
```

- **Batch Size Table**: the estimated peak memory for increasing `batch_size` values, until one may not fit.
- **Suggested batch_size**: the largest batch (in tokens, per GPU) that fits the budget.
- **Est. grad batch**: how many tokens one optimizer step sees, over all GPUs and accumulation steps.
- **Config Validation**: the estimate for the `batch_size` currently in the config. Here 4096 tokens use only about 17% of the GPU.

Treat the suggestion as an upper bound. Set `batch_size` a little below it (here, for example, `24000`) and watch the memory use in the first steps of training.

## Things to keep in mind

- `batch_size` is per GPU and per forward pass (with `batch_type: tokens`). `accum_count` adds forward passes before each optimizer step but does not change memory.
- The vocabulary size is read from the tokenizer files in `src_vocab` / `tgt_vocab`, so run the profiler from the directory where those paths exist. If it cannot read them, it assumes 32,000. A larger vocabulary makes the output layer bigger and the suggested batch smaller.
- The `Seqs` column assumes sentences of 256 tokens (`seq_length=256` in the table title). It only converts tokens to sentences, and adds a small attention term per token. The length limits for training are `src_seq_length_max` / `tgt_seq_length_max`, see [Choosing Sequence Lengths](choosing_sequence_lengths.md).
- The estimate is per token and does not model padding. Long sentences next to short ones in the same batch use more memory than the estimate.
- A bigger batch changes the training dynamics, so the learning rate and warmup may need adjusting. See [Training tips](training_tips.md).

## Options

| Option | Effect |
|---|---|
| `config` | The training YAML (positional). |
| `gpu_memory_gb` | Memory of one GPU in GB (positional). |
| `--vocab_size N` | Use this vocabulary size instead of reading the tokenizer files. |
| `--headroom F` | Fraction of GPU memory treated as usable (default `0.80`). |
| `--allocator_overhead F` | Multiplier for allocator and communication overhead (default `1.50`). |
