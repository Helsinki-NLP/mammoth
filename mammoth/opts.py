""" Implementation of all available options """
import configargparse

from mammoth.transforms import AVAILABLE_TRANSFORMS
from mammoth.distributed import TASK_DISTRIBUTION_STRATEGIES


def config_opts(parser):
    group = parser.add_argument_group("Configuration")
    group.add('-config', '--config', required=False, is_config_file_arg=True, help='Path of the main YAML config file.')
    group.add(
        '-save_config',
        '--save_config',
        required=False,
        is_write_out_config_file_arg=True,
        help='Path where to save the config.',
    )


def _add_logging_opts(parser, is_train=True):
    group = parser.add_argument_group('Logging')
    group.add('--log_file', '-log_file', type=str, default="", help="Output logs to a file under this path.")
    group.add(
        '--structured_log_file',
        '-structured_log_file',
        type=str,
        default="",
        help="Output machine-readable structured logs to a file under this path."
    )
    group.add(
        '--log_file_level',
        '-log_file_level',
        type=str,
        action=StoreLoggingLevelAction,
        choices=StoreLoggingLevelAction.CHOICES,
        default="0",
    )
    group.add(
        '--verbose',
        '-verbose',
        action="store_true",
        help='Print data loading and statistics for all process (default only log the first process shard)'
        if is_train
        else 'Print scores and predictions for each sentence',
    )
    group.add(
        '--verbose_dataloader',
        '-verbose_dataloader',
        action="store_true",
        help='Show DataLoader line checking info from all devices (default: only master device logs). '
             'Useful for debugging dataset continuation across distributed training.'
    )
    group.add(
        '--log_model_structure',
        '-log_model_structure',
        action="store_true",
        help='Print the entire model structure when building the model. Verbose, but useful for debugging.'
    )

    if is_train:
        group.add('--report_every', '-report_every', type=int, default=50, help="Print stats at this interval.")
        group.add('--exp_host', '-exp_host', type=str, default="", help="Send logs to this crayon server.")
        group.add('--exp', '-exp', type=str, default="", help="Name of the experiment for logging.")
        # Use Tensorboard for visualization during training
        group.add(
            '--tensorboard',
            '-tensorboard',
            action="store_true",
            help="Use tensorboard for visualization during training. Must have the library tensorboard >= 1.14.",
        )
        group.add(
            "--tensorboard_log_dir",
            "-tensorboard_log_dir",
            type=str,
            default="runs/mammoth",
            help="Log directory for Tensorboard. This is also the name of the run.",
        )
        group.add(
            '--report_stats_from_parameters',
            '-report_stats_from_parameters',
            action="store_true",
            help="Report parameter-level statistics in tensorboard. "
            "This has a huge impact on performance: only use for debugging.",
        )
        group.add(
            '--report_training_accuracy',
            '-report_trainig_accuracy',
            action="store_true",
            help="Report accuracy for training batches. "
            "This has an impact on performance: only use for debugging, or if no validation set exists.",
        )
        group.add(
            '--report_tflops',
            '-report_tflops',
            action="store_true",
            default=True,
            help="Report TFLOPs/GPU throughput during training. "
            "Uses analytical FLOP counting (Megatron-LM style). Enabled by default.",
        )

    else:
        # Options only during inference
        group.add('--attn_debug', '-attn_debug', action="store_true", help='Print best attn for each word')
        group.add('--align_debug', '-align_debug', action="store_true", help='Print best align for each word')
        group.add('--dump_beam', '-dump_beam', type=str, default="", help='File to dump beam information to.')
        group.add(
            '--n_best',
            '-n_best',
            type=int,
            default=1,
            help="If verbose is set, will output the n_best decoded sentences",
        )


def _add_reproducibility_opts(parser):
    group = parser.add_argument_group('Reproducibility')
    group.add(
        '--seed',
        '-seed',
        type=int,
        required=True,
        help="Set random seed used for better reproducibility between experiments. "
        "Mandatory for multi-gpu training, and for convenience required for all.",
    )


def _add_dynamic_corpus_opts(parser):
    """Options related to training corpus, type: a list of dictionary."""
    group = parser.add_argument_group('Data/Tasks')
    group.add(
        "-tasks",
        "--tasks",
        required=True,
        help="List of datasets and their specifications. See ``examples/*.yaml`` for further details.",
    )
    group.add(
        "-transforms",
        "--transforms",
        default=[],
        nargs="+",
        choices=AVAILABLE_TRANSFORMS.keys(),
        help="Default transform pipeline to apply to data. Can be specified in each corpus of data to override.",
    )


def _add_dynamic_vocabs_opts(parser):
    """Options related to vocabulary.

    Add all options relate to vocabulary to parser.
    """
    group = parser.add_argument_group("Vocab")
    group.add(
        "-src_vocab",
        "--src_vocab",
        required=True,
        help="Path to src (or shared) vocabulary file. "
        "Format: one <word> or <word>\t<count> per line.",
    )
    group.add(
        "-tgt_vocab",
        "--tgt_vocab",
        help="Path to tgt vocabulary file. "
        "Format: one <word> or <word>\t<count> per line.",
    )

    group.add(
        "-src_vocab_size",
        "--src_vocab_size",
        type=int,
        default=None,
        help="Maximum size of the source vocabulary; will silently truncate your vocab file if longer.",
    )
    group.add(
        "-tgt_vocab_size",
        "--tgt_vocab_size",
        type=int,
        default=None,
        help="Maximum size of the target vocabulary; will silently truncate your vocab file if longer."
    )
    group.add(
        "-use_hf_tokenizer",
        "--use_hf_tokenizer",
        action="store_true",
        help="Use HuggingFace tokenizers instead of traditional vocab files. "
        "Vocab paths should point to .json tokenizer files."
    )
    group.add(
        "-add_language_tokens",
        "--add_language_tokens",
        action="store_true",
        default=True,
        help="Automatically add language prefix tokens (src_prefix/tgt_prefix from tasks) "
        "to HuggingFace tokenizers. Only applies when use_hf_tokenizer is True. "
        "Default: True"
    )
    group.add(
        "-decoder_start_with_eos",
        "--decoder_start_with_eos",
        action="store_true",
        default=False,
        help="BART-style decoder start: target sequences begin with </s> (EOS) "
        "followed by <s> (BOS). At inference, primes the decoder with </s> "
        "instead of <s>. Required for BART checkpoints."
    )


def _add_dynamic_transform_opts(parser):
    """Options related to transforms.

    Options that specified in the definitions of each transform class
    at `mammoth/transforms/*.py`.
    """
    for name, transform_cls in AVAILABLE_TRANSFORMS.items():
        transform_cls.add_options(parser)


def dynamic_prepare_opts(parser):
    """Options related to data prepare in dynamic mode.

    Add all dynamic data prepare related options to parser.
    """
    config_opts(parser)
    _add_dynamic_corpus_opts(parser)
    _add_dynamic_vocabs_opts(parser)
    _add_dynamic_transform_opts(parser)


def model_opts(parser):
    """
    These options are passed to the construction of the model.
    Be careful with these as they will be used during translation.
    """

    # Embedding Options
    group = parser.add_argument_group('Model- Embeddings')

    group.add(
        '--enable_embeddingless',
        '-enable_embeddingless',
        action='store_true',
        help="Enable the use of byte-based embeddingless models" +
        "(Shaham et. al, 2021) https://aclanthology.org/2021.naacl-main.17/",
    )

    group.add(
        '--share_encoder_decoder_embeddings',
        '-share_encoder_decoder_embeddings',
        action='store_true',
        help="Share token embeddings between encoder and decoder. "
        "Only works when encoder and decoder use the same vocabulary "
        "and have matching model dimensions.",
    )

    # Encoder-Decoder Options
    group = parser.add_argument_group('Model- Encoder-Decoder')
    group.add(
        '--model_type',
        '-model_type',
        default='text',
        choices=['text'],
        help="Type of source model to use. Allows the system to incorporate non-text inputs. Options are [text].",
    )
    group.add('--model_dtype', '-model_dtype', default='bf16', choices=['fp32', 'fp16', 'bf16'], help='Data type of the model. bf16 (default) suits LUMI (MI250X) and Roihu (GH200). For Puhti (V100 based, no bf16 support), use fp32.')

    # group.add('--layers', '-layers', type=int, default=-1, help='Deprecated')
    group.add('--enc_layers', '-enc_layers', nargs='+', type=int, help='Number of layers in each encoder module')
    group.add('--dec_layers', '-dec_layers', nargs='+', type=int, help='Number of layers in each decoder module')
    group.add(
        '--model_dim',
        '-model_dim',
        type=int,
        default=-1,
        help="Size of Transformer representations (shared for encoder and decoder). "
             "Mutually exclusive with enc_model_dim / dec_model_dim.",
    )
    group.add(
        '--enc_model_dim',
        '-enc_model_dim',
        type=int,
        default=None,
        help="Encoder hidden dimension. Must be set together with dec_model_dim. "
             "Mutually exclusive with model_dim.",
    )
    group.add(
        '--dec_model_dim',
        '-dec_model_dim',
        type=int,
        default=None,
        help="Decoder hidden dimension. Must be set together with enc_model_dim. "
             "Mutually exclusive with model_dim.",
    )
    # Attention options
    group = parser.add_argument_group('Model- Attention')

    # Sliding window attention options (Flash Attention 2)
    group.add(
        '--enc_sliding_window',
        '-enc_sliding_window',
        type=int,
        default=-1,
        help='Sliding window size for encoder attention (total context, symmetric). '
             '-1 = disabled (full attention). Requires Flash Attention 2. '
             'Reduces memory for long sequences. Example: 128 = attend to ±64 tokens.'
    )
    group.add(
        '--dec_sliding_window',
        '-dec_sliding_window',
        type=int,
        default=-1,
        help='Sliding window size for decoder attention (total context, symmetric). '
             '-1 = disabled (full attention). Requires Flash Attention 2. '
             'Causal masking is automatically applied. Example: 128 = attend to ±64 tokens.'
    )
    group.add(
        '--enc_global_attn_every_n_layers',
        '-enc_global_attn_every_n_layers',
        type=int,
        default=3,
        help='Encoder: every Nth layer uses global attention (full context), others use sliding window. '
             'Interleaved pattern from ModernBERT. Layer 0, N, 2N, ... get global attention. '
             'Only applies if enc_sliding_window > 0. Default: 3'
    )
    group.add(
        '--dec_global_attn_every_n_layers',
        '-dec_global_attn_every_n_layers',
        type=int,
        default=3,
        help='Decoder: every Nth layer uses global attention (full context), others use sliding window. '
             'Interleaved pattern from ModernBERT. Layer 0, N, 2N, ... get global attention. '
             'Only applies if dec_sliding_window > 0. Default: 3'
    )
    group.add(
        '--enc_global_rope_theta',
        '-enc_global_rope_theta',
        type=float,
        default=160000.0,
        help='Encoder: RoPE theta for global attention layers (every Nth layer). '
             'Higher values allow for longer context modeling. Default: 160000.0 (ModernBERT style). '
             'Only applies if enc_sliding_window > 0 and rotary_pos_emb is enabled.'
    )
    group.add(
        '--enc_local_rope_theta',
        '-enc_local_rope_theta',
        type=float,
        default=10000.0,
        help='Encoder: RoPE theta for local sliding window attention layers. '
             'Standard value for most transformer models. Default: 10000.0. '
             'Only applies if enc_sliding_window > 0 and rotary_pos_emb is enabled.'
    )
    group.add(
        '--dec_global_rope_theta',
        '-dec_global_rope_theta',
        type=float,
        default=160000.0,
        help='Decoder: RoPE theta for global attention layers (every Nth layer). '
             'Higher values allow for longer context modeling. Default: 160000.0 (ModernBERT style). '
             'Only applies if dec_sliding_window > 0 and rotary_pos_emb is enabled.'
    )
    group.add(
        '--dec_local_rope_theta',
        '-dec_local_rope_theta',
        type=float,
        default=10000.0,
        help='Decoder: RoPE theta for local sliding window attention layers. '
             'Standard value for most transformer models. Default: 10000.0. '
             'Only applies if dec_sliding_window > 0 and rotary_pos_emb is enabled.'
    )

    # TODO is this actually in use?
    group.add(
        '--max_relative_positions',
        '-max_relative_positions',
        type=int,
        default=0,
        help="Maximum distance between inputs in relative "
        "positions representations. "
        "For more detailed information, see: "
        "https://arxiv.org/pdf/1803.02155.pdf",
    )
    group.add(
        '--heads', '-heads', type=int, default=8,
        help='Number of attention heads. model_dim must be divisible by heads.',
    )
    group.add(
        '--ff_mult', '-ff_mult', type=float, default=None,
        help='FFN inner dimension multiplier: ff_inner = model_dim * ff_mult. '
             'If unset, the default is chosen from ff_activation: 2.67 (≈ 8/3, matches parameter '
             'count of a 4× GELU FFN) for swiglu, 4.0 for gelu.',
    )
    group.add(
        '--ff_activation', '-ff_activation', type=str, default='swiglu',
        choices=['swiglu', 'gelu'],
        help='Activation function for feed-forward layers in native transformer blocks. '
             'Choices: swiglu (default), gelu. SWiGLU uses 3 matrices (gate, up, down), '
             'GELU uses 2 matrices (up, down).',
    )
    group.add(
        '--rotary_pos_emb', '-rotary_pos_emb', action='store_true', default=False,
        help='Use rotary positional embeddings (RoPE) instead of absolute positional embeddings.',
    )
    group.add(
        '--rope_theta', '-rope_theta', type=float, default=10000.0,
        help='RoPE base (theta) of the encoder and decoder rotary embeddings. Saved with the '
             'model (checkpoint frame and HF config), so inference uses the trained value. '
             'Decoders with dec_sliding_window > 0 use dec_global/local_rope_theta instead.',
    )
    group.add(
        '--post_emb_norm', '-post_emb_norm', action='store_true', default=False,
        help='Apply RMSNorm after the token embedding.',
    )
    group.add(
        '--attn_dropout', '-attn_dropout', type=float, default=0.0,
        help='Dropout probability inside attention (applied to the attention weights).',
    )
    group.add(
        '--ff_dropout', '-ff_dropout', type=float, default=0.0,
        help='Dropout probability inside the feed-forward sublayer.',
    )

    # Generator and loss options.
    group = parser.add_argument_group('Generator')
    group.add(
        '--generator_function',
        '-generator_function',
        default="softmax",
        choices=["softmax"],
        help="Which function to use for generating "
        "probabilities over the target vocabulary (choices: "
        "softmax)",
    )
    group.add(
        '--loss_scale',
        '-loss_scale',
        type=float,
        default=0.0,
        help="For FP16 training, the static loss scale to use. If not set, the loss scale is dynamically computed.",
    )
    group.add(
        '--apex_opt_level',
        '-apex_opt_level',
        type=str,
        default="O1",
        choices=["O0", "O1", "O2", "O3"],
        help="For FP16 training, the opt_level to use. See https://nvidia.github.io/apex/amp.html#opt-levels.",
    )

    # attention bridge options
    group = parser.add_argument_group("Attention bridge")
    group.add(
        '--hidden_ab_size', '-hidden_ab_size', type=int, default=2048, help="""Size of attention bridge hidden states"""
    )
    group.add(
        '--ab_fixed_length',
        '-ab_fixed_length',
        type=int,
        default=50,
        help="Number of attention heads in attention bridge (fixed length of output)",
    )
    group.add(
        '--ab_layers',
        '-ab_layers',
        nargs='*',
        default=[],
        choices=['lin', 'simple', 'transformer', 'perceiver', 'feedforward'],
        help="Composition of the attention bridge",
    )
    group.add(
        '--ab_layer_norm',
        '-ab_layer_norm',
        type=str,
        default='layernorm',
        choices=['none', 'rmsnorm', 'layernorm'],
        help="""Use layer normalization after lin, simple and feedforward bridge layers""",
    )
    group.add(
        '--ab_heads', '-ab_heads', type=int, default=8,
        help='Number of heads for transformer self-attention. '
        ' Semi-obsolete: not used for x-transformers, only used for some attention bridge configuations.'
    )
    group.add(
        '--dropout',
        '-dropout',
        type=float,
        default=[0.3],
        nargs='+',
        help="Dropout probability; Legacy: applied in the attention bridge",
    )
    group.add(
        '--attention_dropout',
        '-attention_dropout',
        type=float,
        default=[0.1],
        nargs='+',
        help="Attention Dropout probability; Legacy: applied in the attention bridge",
    )


def _add_train_general_opts(parser):
    """General options for training"""
    group = parser.add_argument_group('General')
    # TODO maybe relevant for issue #53
    # group.add('--data_type', '-data_type', default="text", help="Type of the source input. Options are [text].")

    group.add(
        '--save_model',
        '-save_model',
        default='model',
        help="Model filename (the model will be saved as <save_model>_N.pt where N is the number of steps",
    )

    group.add(
        '--save_checkpoint_steps',
        '-save_checkpoint_steps',
        type=int,
        default=0,
        help="Save a checkpoint every X steps. "
        "Required when save_strategy='steps'. "
        "Ignored for metric-based strategies (best_*), which save at validation time (--valid_steps).",
    )
    group.add(
        '--keep_checkpoint',
        '-keep_checkpoint',
        type=int,
        default=-1,
        help="Keep X checkpoints (negative: keep all). "
        "Works with --save_strategy to determine rotation behavior: "
        "FIFO for 'steps', metric-based for 'best_only'/'best_and_last'/'best_n'.",
    )
    group.add(
        '--save_strategy',
        '-save_strategy',
        type=str,
        default='steps',
        choices=['steps', 'best_only', 'best_and_last', 'best_n'],
        help="Checkpoint saving strategy. "
        "'steps': save every save_checkpoint_steps (FIFO rotation); "
        "'best_only': keep only the best checkpoint by metric; "
        "'best_and_last': keep the best + keep_checkpoint most recent; "
        "'best_n': keep the top keep_checkpoint checkpoints by metric. "
        "The metric-based strategies (``best_*``) save at validation frequency (--valid_steps), "
        "not --save_checkpoint_steps. Use --keep_checkpoint to control how many to keep.",
    )
    group.add(
        '--metric_for_best_model',
        '-metric_for_best_model',
        type=str,
        default='mean_ppl',
        choices=['mean_bleu', 'mean_chrf', 'mean_metricx', 'mean_ppl'],
        help="Validation metric that picks the best checkpoint and drives early stopping, "
        "averaged over all validated tasks on all devices:\n"
        "  'mean_ppl': mean of per-device perplexity (lower is better)\n"
        "  'mean_bleu' / 'mean_chrf': mean of per-task BLEU / chrF (higher is better; "
        "requires it in --valid_metrics)\n"
        "  'mean_metricx': mean of per-task MetricX error scores (lower is better; "
        "requires 'metricx' in --valid_metrics)",
    )
    group.add('--train_steps', '-train_steps', type=int, default=100000, help='Number of training steps')
    group.add('--epochs', '-epochs', type=int, default=0, help='Deprecated epochs see train_steps')
    group.add('--valid_steps', '-valid_steps', type=int, default=10000, help='Perfom validation every X steps')
    group.add('--valid_start', '-valid_start', type=int, default=0, help='Start regular validation at X steps')
    group.add('--valid_timeout', '-valid_timeout', type=int, default=None, help='Timeout for validation runs in seconds')
    group.add('--valid_decode_timeout', '-valid_decode_timeout', type=int, default=None, help='Timeout for decoding onebatch during validation runs (in seconds)')
    group.add('--valid_max_length', '-valid_max_length', type=int, default=None, help='Maximum sequence length during validation.')
    group.add('--valid_at_start', '-valid_at_start', action='store_true', help='Perform validation before training starts')
    group.add('--valid_max_batches', '-valid_max_batches', type=int, default=None, help='Maximum number of batches used for validation.')
    group.add(
        '--valid_metrics',
        '-valid_metrics',
        nargs='*',
        default=[],
        help="Additional validation metrics: 'bleu', 'chrf', 'metricx'. "
        "'metricx' loads a MetricX model (see --metricx_model) on every GPU that validates.",
    )
    group.add(
        '--metricx_model',
        '-metricx_model',
        type=str,
        default='google/metricx-24-hybrid-large-v2p6-bfloat16',
        help="MetricX checkpoint (HF hub id or local dir) for --valid_metrics metricx. "
        "Kept on CPU between validations.",
    )
    group.add(
        '--metricx_tokenizer',
        '-metricx_tokenizer',
        type=str,
        default='google/mt5-xl',
        help='Tokenizer for --metricx_model (upstream uses google/mt5-xl for all sizes).',
    )
    group.add('--metricx_batch_size', '-metricx_batch_size', type=int, default=8, help='Segments per MetricX forward pass.')
    group.add(
        '--early_stopping',
        '-early_stopping',
        type=int,
        default=0,
        help='Number of validations without improvement in --metric_for_best_model before stopping.',
    )

    # GPU
    group = parser.add_argument_group('Computation Environment')
    group.add('--gpu_ranks', '-gpu_ranks', default=[], nargs='*', type=int, help="list of ranks of each process.")
    group.add('--n_nodes', '-n_nodes', default=1, type=int, help="total number of training nodes.")
    group.add(
        '--node_rank',
        '-node_rank',
        required=True,
        type=int,
        help="index of current node (0-based). "
             "When using non-distributed training (CPU, single-GPU), set to 0"
    )
    group.add('--world_size', '-world_size', default=1, type=int, help="total number of distributed processes.")
    # TODO is gpu_backend actually in use?
    group.add('--gpu_backend', '-gpu_backend', default="nccl", type=str, help="Type of torch distributed backend")
    group.add(
        '--gpu_verbose_level',
        '-gpu_verbose_level',
        default=0,
        type=int,
        help="Gives more info on each process per GPU.",
    )
    group.add(
        '--master_ip', '-master_ip', default="localhost", type=str, help="IP of master for torch.distributed training."
    )
    group.add(
        '--master_port', '-master_port', default=10000, type=int, help="Port of master for torch.distributed training."
    )
    group.add(
        '--queue_size', '-queue_size', default=80, type=int, help="Size of queue for each process in producer/consumer"
    )
    group.add(
        '--prefetch_buffer_size', '-prefetch_buffer_size', default=16, type=int,
        help="Size of prefetch buffer for background thread batch prefetching. "
             "Larger values hide longer disk I/O latency but use more memory. "
             "Recommended: 16-32 for datasets with occasional slow batches."
    )

    _add_reproducibility_opts(parser)

    # Init options
    group = parser.add_argument_group('Initialization')
    group.add(
        '--param_init',
        '-param_init',
        type=float,
        default=0.1,
        help="Legacy opt for attention bridge. Parameters are initialized over uniform distribution "
        "with support (-param_init, param_init). "
        "Use 0 to not use initialization",
    )
    group.add(
        '--param_init_glorot',
        '-param_init_glorot',
        action='store_true',
        help="Legacy opt for attention bridge. Init parameters with xavier_uniform.",
    )

    group.add(
        '--train_from',
        '-train_from',
        default='',
        type=str,
        help="If training from a checkpoint then this is the path to the pretrained model's state_dict.",
    )
    group.add(
        '--override_checkpoint_vocab',
        '-override_checkpoint_vocab',
        action='store_true',
        help="When training from checkpoint, override the checkpoint's vocabulary with the one specified in config. "
             "This allows using different tokenizers than the ones baked into the checkpoint. "
             "Default: False (use checkpoint vocabulary).",
    )
    group.add(
        '--reset_optim',
        '-reset_optim',
        default='none',
        choices=['none', 'all', 'states', 'keep_states'],
        help="Controls which parts of optimizer to load from checkpoint when using --train_from. "
             "This is a 2x2 matrix of [Optimizer State] × [Training Step]: "
             "\n"
             "'none': KEEP state + KEEP step → True resumption after interruption. "
             "Loads optimizer state (momentum, variance buffers) and continues from checkpoint's training step. "
             "CRITICAL: Your config's 'optim' must match the optimizer used to create the checkpoint. "
             "\n"
             "'keep_states': KEEP state + RESET step to 1 → Restart LR schedule with same optimizer. "
             "Useful when you want to change learning rate schedule but preserve optimizer momentum. "
             "\n"
             "'states': RESET state + KEEP step → Switch optimizer mid-training. "
             "Loads checkpoint's training step but builds fresh optimizer state. "
             "Use when switching optimizer types (e.g., Adam → Adafactor). "
             "\n"
             "'all': RESET state + RESET step to 1 → Fine-tuning from scratch. "
             "Only loads model weights, starts fresh training with new optimizer and step=1. "
             "\n"
             "IMPORTANT: Checkpoints do NOT save optimizer configuration (optim, learning_rate, etc). "
             "The optimizer type is ALWAYS from your config file, regardless of reset_optim value. "
             "Checkpoints only save: (1) model architecture, (2) model weights, (3) optimizer state buffers.",
    )
    group.add(
        '--allow_partial_checkpoint',
        '-allow_partial_checkpoint',
        # Deprecated alias, kept so old configs keep working
        '--yes_i_messed_with_the_checkpoint',
        '-yes_i_messed_with_the_checkpoint',
        dest='allow_partial_checkpoint',
        action='store_true',
        help="Continue loading when the checkpoint does not cover the whole model "
             "(missing component files, missing/unexpected keys, or missing optimizer state). "
             "Uncovered parameters keep their fresh random initialization. "
             "Needed when extending a trained model with new components (languages, sharing groups, stacks). "
             "WARNING: a typo in a sharing group or a wrong checkpoint prefix looks exactly the same, "
             "so check the logged list of reinitialized components. "
             "--yes_i_messed_with_the_checkpoint is a deprecated alias.",
    )

    # Granular parameter freezing
    group = parser.add_argument_group('Fine-grained Parameter Freezing')
    group.add(
        '--freeze_encoder',
        '-freeze_encoder',
        action='store_true',
        help="Freeze all encoder parameters (attention and feedforward layers). "
             "Does not affect embeddings unless --freeze_encoder_embeddings is also set. "
             "Adapters remain trainable if configured.",
    )
    group.add(
        '--freeze_decoder',
        '-freeze_decoder',
        action='store_true',
        help="Freeze all decoder parameters (self-attention, cross-attention, feedforward, "
             "sandwich-norm post-branch norms where present, and the vocabulary output "
             "projection). "
             "Does not affect embeddings unless --freeze_decoder_embeddings is also set. "
             "Adapters remain trainable if configured. "
             "Can be combined with --freeze_cross_attention=false to keep only cross-attention trainable.",
    )
    group.add(
        '--freeze_encoder_embeddings',
        '-freeze_encoder_embeddings',
        action='store_true',
        help="Freeze encoder token embeddings and the shared post-embedding norm. "
             "Can be used independently or with --freeze_encoder.",
    )
    group.add(
        '--freeze_decoder_embeddings',
        '-freeze_decoder_embeddings',
        action='store_true',
        help="Freeze decoder token embeddings and the shared post-embedding norm. "
             "Can be used independently or with --freeze_decoder.",
    )
    group.add(
        '--freeze_cross_attention',
        '-freeze_cross_attention',
        action='store_true',
        help="Freeze only cross-attention layers in the decoder. "
             "Useful for adapting decoder to new encoder representations while preserving "
             "the encoder-decoder alignment learned during pretraining. "
             "Mutually exclusive with --freeze_decoder (decoder freeze takes precedence).",
    )
    group.add(
        '--freeze_attention_bridge',
        '-freeze_attention_bridge',
        action='store_true',
        help="Freeze the attention bridge between encoder and decoder if present. "
             "Only applies when attention bridge is configured (ab_layers is not empty) "
             "and encoder/decoder dimensions match. Has no effect if attention bridge does not exist.",
    )
    group.add(
        '--freeze_decoder_except_cross_attention',
        '-freeze_decoder_except_cross_attention',
        action='store_true',
        help="Freeze decoder self-attention, feedforward, sandwich-norm post-branch norms "
             "(where present), and the vocabulary output projection, but keep cross-attention "
             "trainable. "
             "Useful for adapting how decoder attends to encoder representations while keeping "
             "decoder's internal processing frozen. Adapters remain trainable if configured. "
             "Mutually exclusive with --freeze_decoder and --freeze_cross_attention.",
    )
    group.add(
        '--freeze_components',
        '-freeze_components',
        nargs='*',
        default=[],
        help="Freeze the model components matching any of these patterns; all others stay trainable. "
             "A component is a checkpoint shard, named e.g. encoder_0_all, src_embeddings_sme, "
             "decoder_wrapper_eng, encoder_adapter_0_g_x, attention_bridge "
             "(list them with scripts/count_params.py --by component). "
             "Patterns are fnmatch wildcards (quote them on the command line). "
             "``@pretrained`` selects every component that has a shard in the --train_from checkpoint, "
             "so only newly added components (e.g. a new language) are trained. "
             "Adapters are only frozen by patterns containing 'adapter'. "
             "Every pattern must match at least one component. "
             "Combined with the other freeze_* options (union). "
             "Mutually exclusive with --train_components.",
    )
    group.add(
        '--train_components',
        '-train_components',
        nargs='*',
        default=[],
        help="Train only the model components matching any of these patterns (same syntax as "
             "--freeze_components, including ``@pretrained``); freeze all others. "
             "Adapters always stay trainable. "
             "Mutually exclusive with --freeze_components.",
    )

    # Optimization options
    group = parser.add_argument_group('Batching')
    group.add('--batch_size', '-batch_size', type=int, default=64, help='Maximum batch size for training')
    group.add('--valid_batch_size', '-valid_batch_size', type=int, default=32, help='Maximum batch size counted in SENTENCES for validation')
    group.add(
        '--batch_size_multiple',
        '-batch_size_multiple',
        type=int,
        default=None,
        help='Batch size multiple for token batches.',
    )
    group.add(
        '--batch_type',
        '-batch_type',
        default='sents',
        choices=["sents", "tokens"],
        help="Batch grouping for batch_size. Standard is sents. Tokens will do dynamic batching",
    )
    group.add(
        '--pad_to_max_length',
        '-pad_to_max_length',
        action='store_true',
        help='Pad all minibatches to max_length instead of to the length of the longest sequence in the minibatch. '
        'Using this together with batch_type=sents results in tensors of a fixed shape.'
    )
    group.add(
        '--max_length',
        '-max_length',
        type=int,
        default=256,
        help=(
            'Maximum sequence length. Optional in training (RoPE has no fixed position table). It '
            '(1) sets the padded batch length when --pad_to_max_length is enabled; '
            '(2) caps the number of tokens generated during validation decoding when --valid_max_length is not set.'
        ),
    )
    group.add(
        '--task_distribution_strategy',
        '-task_distribution_strategy',
        choices=TASK_DISTRIBUTION_STRATEGIES.keys(),
        default='weighted_sampling',
        help="Strategy for the order in which tasks (e.g. language pairs) are scheduled for training"
    )
    group.add(
        "-lookahead_minibatches",
        "--lookahead_minibatches",
        type=int,
        default=4,
        help="The number of minibatches that SimpleLookAheadBucketing will read into a maxibatch, "
        "pessimisticly sort by length, split into minibatches, and yield in one go. "
        "Recommended value: same as accum_count, or at least a multiple of it."
    )
    group.add(
        "-max_look_ahead_sentences",
        "--max_look_ahead_sentences",
        type=int,
        default=2048,
        help="(Maximum) number of sentence pairs that SimpleLookAheadBucketing can attempt to add to the maxibatch. "
        "This is mainly a failsafe in case some corpus contains very short examples.",
    )

    group.add(
        '--optim',
        '-optim',
        default='sgd',
        choices=['sgd', 'adagrad', 'adadelta', 'adam', 'adamw', 'adafactor'],
        help="Optimization method.",
    )
    group.add(
        '--adagrad_accumulator_init',
        '-adagrad_accumulator_init',
        type=float,
        default=0.0,
        help="Initializes the accumulator values in adagrad. "
        "Mirrors the initial_accumulator_value option "
        "in the tensorflow adagrad (use 0.1 for their default).",
    )
    group.add(
        '--max_grad_norm',
        '-max_grad_norm',
        type=float,
        default=1.0,
        help="If the norm of the gradient vector exceeds this, "
        "renormalize it to have the norm equal to "
        "max_grad_norm",
    )
    group.add(
        '--weight_decay',
        '-weight_decay',
        type=float,
        default=0.0,
        help="L2 penalty (weight decay) regularizer",
    )
    group.add(
        '--dropout_steps', '-dropout_steps', type=int, nargs='+', default=[0], help="Steps at which dropout changes."
    )
    group.add(
        '--adam_beta1',
        '-adam_beta1',
        type=float,
        default=0.9,
        help="The beta1 parameter used by Adam. "
        "Almost without exception a value of 0.9 is used in "
        "the literature, seemingly giving good results, "
        "so we would discourage changing this value from "
        "the default without due consideration.",
    )
    group.add(
        '--adam_beta2',
        '-adam_beta2',
        type=float,
        default=0.999,
        help='The beta2 parameter used by Adam. '
        'Typically a value of 0.999 is recommended, as this is '
        'the value suggested by the original paper describing '
        'Adam, and is also the value adopted in other frameworks '
        'such as Tensorflow and Keras, i.e. see: '
        'https://www.tensorflow.org/api_docs/python/tf/compat/v1/train/AdamOptimizer'
        ' or https://keras.io/optimizers/ . '
        'Whereas recently the paper "Attention is All You Need" '
        'suggested a value of 0.98 for beta2, this parameter may '
        'not work well for normal models / default '
        'baselines.',
    )
    group.add(
        '--label_smoothing',
        '-label_smoothing',
        type=float,
        default=0.0,
        help="Label smoothing value epsilon. "
        "Probabilities of all non-true labels "
        "will be smoothed by epsilon / (vocab_size - 1). "
        "Set to zero to turn off label smoothing. "
        "For more detailed information, see: "
        "https://arxiv.org/abs/1512.00567",
    )
    group.add(
        '--average_decay',
        '-average_decay',
        type=float,
        default=0.0,
        help="Moving average decay. "
        "Set to other than 0 (e.g. 1e-4) to activate. "
        "Similar to Marian NMT implementation: "
        "http://www.aclweb.org/anthology/P18-4020 "
        "For more detail on Exponential Moving Average: "
        "https://en.wikipedia.org/wiki/Moving_average",
    )
    group.add(
        '--average_every',
        '-average_every',
        type=int,
        default=1,
        help="Step for moving average. Default is every update, if -average_decay is set.",
    )
    group.add(
        '--normalization',
        '-normalization',
        default='sents',
        choices=["sents", "tokens"],
        help='Normalization method of the gradient.',
    )
    group.add(
        '--accum_count',
        '-accum_count',
        type=int,
        nargs='+',
        default=[1],
        help="Accumulate gradient this many times. "
        "Approximately equivalent to updating "
        "batch_size * accum_count batches at once. "
        "Recommended for Transformer.",
    )
    group.add(
        '--accum_steps',
        '-accum_steps',
        type=int,
        nargs='+',
        default=[0],
        help="Steps at which accum_count values change",
    )

    group.add(
        '--learning_rate',
        '-learning_rate',
        type=float,
        default=1.0,
        help="Starting learning rate. ",
        # "Recommended settings: sgd = TBD, adagrad = TBD, adadelta = TBD, adam = TBD",
    )
    group.add(
        '--learning_rate_decay',
        '-learning_rate_decay',
        type=float,
        default=0.5,
        help="If update_learning_rate, decay learning rate by "
        "this much if steps have gone past "
        "start_decay_steps",
    )
    group.add(
        '--start_decay_steps',
        '-start_decay_steps',
        type=int,
        default=50000,
        help="Start decaying every decay_steps after start_decay_steps",
    )
    group.add('--decay_steps', '-decay_steps', type=int, default=10000, help="Decay every decay_steps")

    group.add(
        '--decay_method',
        '-decay_method',
        type=str,
        default="none",
        choices=['noam', 'noamwd', 'rsqrt', 'linear_warmup', 'none'],
        help="Use a custom decay rate.",
    )
    group.add(
        '--warmup_steps', '-warmup_steps', type=int, default=4000, help="Number of warmup steps for custom decay."
    )
    _add_logging_opts(parser, is_train=True)


def train_opts(parser):
    """All options used in train."""
    # options relate to data preprare
    dynamic_prepare_opts(parser)
    # options relate to train
    model_opts(parser)
    _add_train_general_opts(parser)
    # Add decoding options for validation during training (skip reproducibility since already added)
    _add_decoding_opts(parser, include_reproducibility=False)


def _str2bool(value):
    """Parse true/false style values for boolean options that default to True."""
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ('true', 't', 'yes', 'y', '1', 'on'):
        return True
    if v in ('false', 'f', 'no', 'n', '0', 'off'):
        return False
    raise configargparse.ArgumentTypeError(f"Expected true or false, got {value!r}")


def _add_decoding_opts(parser, include_reproducibility=True):
    group = parser.add_argument_group('Beam Search')
    beam_size = group.add('--beam_size', '-beam_size', type=int, default=1, help='Beam size')
    group.add('--ratio', '-ratio', type=float, default=-0.0, help="Ratio based beam stop condition")

    group = parser.add_argument_group('Random Sampling')
    group.add(
        '--random_sampling_topk',
        '-random_sampling_topk',
        default=0,
        type=int,
        help="Set this to -1 to do random sampling from full "
        "distribution. Set this to value k>1 to do random "
        "sampling restricted to the k most likely next tokens. "
        "Set this to 1 to use argmax.",
    )
    group.add(
        '--random_sampling_topp',
        '-random_sampling_topp',
        default=0.0,
        type=float,
        help="Probability for top-p/nucleus sampling. Restrict tokens"
        " to the most likely until the cumulated probability is"
        " over p. In range [0, 1]."
        " https://arxiv.org/abs/1904.09751",
    )
    group.add(
        '--random_sampling_temp',
        '-random_sampling_temp',
        default=1.0,
        type=float,
        help="If doing random sampling, divide the logits by this before computing softmax during decoding.",
    )
    group._group_actions.append(beam_size)
    if include_reproducibility:
        _add_reproducibility_opts(parser)

    group = parser.add_argument_group('Penalties', '.. Note:: Coverage Penalty is not available in sampling.')
    # Alpha and Beta values for Google Length + Coverage penalty
    # Described here: https://arxiv.org/pdf/1609.08144.pdf, Section 7
    # Length penalty options
    group.add(
        '--length_penalty',
        '-length_penalty',
        default='none',
        choices=['none', 'wu', 'avg'],
        help="Length Penalty to use.",
    )
    group.add(
        '--alpha',
        '-alpha',
        type=float,
        default=0.0,
        help="Google NMT length penalty parameter (higher = longer generation)",
    )
    # Coverage penalty options
    group.add(
        '--coverage_penalty',
        '-coverage_penalty',
        default='none',
        choices=['none', 'wu', 'summary'],
        help="Coverage Penalty to use. Only available in beam search.",
    )
    group.add('--beta', '-beta', type=float, default=-0.0, help="Coverage penalty parameter")
    group.add(
        '--stepwise_penalty',
        '-stepwise_penalty',
        action='store_true',
        help="Apply coverage penalty at every decoding step. Helpful for summary penalty.",
    )

    group = parser.add_argument_group(
        'Decoding tricks', '.. Tip:: Following options can be used to limit the decoding length or content.'
    )
    # Decoding Length constraint
    group.add('--min_length', '-min_length', type=int, default=0, help='Minimum prediction length')
    # Only add max_length if not already added (training opts already has it)
    if include_reproducibility:
        group.add(
            '--max_length',
            '-max_length',
            type=int,
            default=256,
            required=True,
            help='Maximum number of tokens generated per sentence during inference.',
        )
    group.add(
        '--max_sent_length', '-max_sent_length', action=DeprecateAction, help="Deprecated, use `-max_length` instead"
    )
    # Decoding content constraint
    group.add(
        '--block_ngram_repeat',
        '-block_ngram_repeat',
        type=int,
        default=0,
        help='Block repetition of ngrams during decoding.',
    )
    group.add(
        '--ignore_when_blocking',
        '-ignore_when_blocking',
        nargs='+',
        type=str,
        default=[],
        help="Ignore these strings when blocking repeats. You want to block sentence delimiters.",
    )
    group.add(
        '--replace_unk',
        '-replace_unk',
        action="store_true",
        help="Replace the generated UNK tokens with the "
        "source token that had highest attention weight. If "
        "phrase_table is provided, it will look up the "
        "identified source token and give the corresponding "
        "target token. If it is not provided (or the identified "
        "source token does not exist in the table), then it "
        "will copy the source token.",
    )
    group.add(
        '--ban_unk_token',
        '-ban_unk_token',
        action="store_true",
        help="Prevent unk token generation by setting unk proba to 0",
    )
    group.add(
        '--kv_cache',
        '-kv_cache',
        type=_str2bool,
        nargs='?',
        const=True,
        default=True,
        help="Use the decoder KV cache (true/false, default true). With false, "
        "the full target prefix is re-encoded at every step: much slower, "
        "only useful for debugging or for checking that cached decoding "
        "gives the same output.",
    )
    group.add(
        '--phrase_table',
        '-phrase_table',
        type=str,
        default="",
        help="If phrase_table is provided (with replace_unk), it will "
        "look up the identified source token and give the "
        "corresponding target token. If it is not provided "
        "(or the identified source token does not exist in "
        "the table), then it will copy the source token.",
    )

def translate_opts(parser, dynamic=False):
    """Translation / inference options"""
    group = parser.add_argument_group('Model')
    group.add(
        '--model',
        '-model',
        dest='models',
        metavar='MODEL',
        nargs='+',
        type=str,
        default=[],
        required=True,
        help="Path to the checkpoint directory or model .pt file(s). "
             "Passing a directory is recommended: the best checkpoint "
             "(``*_best_frame.pt``) is loaded automatically, or the latest "
             "step checkpoint if no best checkpoint exists. "
             "Multiple models can be specified for ensemble decoding.",
    )
    group.add(
        '--fp32',
        '-fp32',
        action='store_true',
        help="Force the model to be in FP32 because FP16 is very slow on GTX1080(ti).",
    )
    group.add('--int8', '-int8', action='store_true', help="Enable dynamic 8-bit quantization (CPU only).")
    group.add(
        '--avg_raw_probs',
        '-avg_raw_probs',
        action='store_true',
        help="If this is set, during ensembling scores from "
        "different models will be combined by averaging their "
        "raw probabilities and then taking the log. Otherwise, "
        "the log probabilities will be averaged directly. "
        "Necessary for models whose output layers can assign "
        "zero probability.",
    )
    group.add(
        '--task_id',
        '-task_id',
        nargs='+',
        required=True,
        help="Task id(s) to translate, run one after another. Each task id selects the components to load. "
        "A task may set its own 'src', 'tgt' and 'output' under 'tasks.<task_id>' in the config; "
        "otherwise the top-level --src/--tgt/--output are used.",
    )

    group = parser.add_argument_group('Data')
    group.add('--data_type', '-data_type', default="text", help="Type of the source input. Options: [text].")

    group.add(
        '--src',
        '-src',
        help="Source sequence to decode (one line per sequence). Required unless every task sets 'src' in the config.",
    )
    group.add(
        "-src_feats",
        "--src_feats",
        required=False,
        help="Source sequence features (dict format). "
        "Ex: {'feat_0': '../data.txt.feats0', 'feat_1': '../data.txt.feats1'}",
    )  # noqa: E501
    group.add('--tgt', '-tgt', help='True target sequence (optional)')
    group.add(
        '--shard_size',
        '-shard_size',
        type=int,
        default=10000,
        help="Divide src and tgt (if applicable) into "
        "smaller multiple src and tgt files, then "
        "build shards, each shard will have "
        "opts.shard_size samples except last shard. "
        "shard_size=0 means no segmentation "
        "shard_size>0 means segment dataset into multiple shards, "
        "each shard has shard_size samples",
    )
    group.add(
        '--output',
        '-output',
        default='pred.txt',
        help="Path to output the predictions (each line will be the decoded sequence",
    )
    group.add('--report_align', '-report_align', action='store_true', help="Report alignment for each translation.")
    group.add('--report_time', '-report_time', action='store_true', help="Report some translation time metrics")

    # Adding options relate to decoding strategy
    _add_decoding_opts(parser)

    # Adding option for logging
    _add_logging_opts(parser, is_train=False)

    group = parser.add_argument_group('Efficiency')
    group.add('--batch_size', '-batch_size', type=int, default=200, help='Batch size')
    group.add(
        '--batch_type',
        '-batch_type',
        default='tokens',
        choices=["sents", "tokens"],
        help="Batch grouping for batch_size. Standard is tokens (max of src and tgt). Sents is unimplemented.",
    )
    group.add('--gpu_rank', '-gpu_rank', type=int, default=-1, help="Device to run on")

    group.add(
        "--output_model",
        "-output_model",
        required=False,
        help="Path to the model output",
    )


# Copyright 2016 The Chromium Authors. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be
# found in the LICENSE file.


class StoreLoggingLevelAction(configargparse.Action):
    """Convert string to logging level"""

    import logging

    LEVELS = {
        "CRITICAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARNING": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
        "NOTSET": logging.NOTSET,
    }

    CHOICES = list(LEVELS.keys()) + [str(_) for _ in LEVELS.values()]

    def __init__(self, option_strings, dest, help=None, **kwargs):
        super(StoreLoggingLevelAction, self).__init__(option_strings, dest, help=help, **kwargs)

    def __call__(self, parser, namespace, value, option_string=None):
        # Get the key 'value' in the dict, or just use 'value'
        level = StoreLoggingLevelAction.LEVELS.get(value, value)
        setattr(namespace, self.dest, level)


class DeprecateAction(configargparse.Action):
    """Deprecate action"""

    def __init__(self, option_strings, dest, help=None, **kwargs):
        super(DeprecateAction, self).__init__(option_strings, dest, nargs=0, help=help, **kwargs)

    def __call__(self, parser, namespace, values, flag_name):
        help = self.help if self.help is not None else ""
        msg = "Flag '%s' is deprecated. %s" % (flag_name, help)
        raise configargparse.ArgumentTypeError(msg)
