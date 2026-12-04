"""
MAMMOTH HuggingFace Integration

Bidirectional conversion between MAMMOTH and HuggingFace formats.

Structure:
    - to_hf/: Convert MAMMOTH → HuggingFace format
    - from_hf/: Convert HuggingFace → MAMMOTH format

Quick Start:

    # Convert a HF model to MAMMOTH (CLI: mammoth_import_hf)
    from mammoth.hf_integration.from_hf import convert_hf_to_mammoth
    convert_hf_to_mammoth("google/gemma-3-270m", "./models/gemma3/model")

    # Convert a MAMMOTH model to HF: CLI mammoth_export_hf
"""

# Legacy compatibility - keep AutoModel registration for to_hf functionality
try:
    from transformers import AutoConfig, AutoModelForSeq2SeqLM
    from mammoth.hf_integration.to_hf.configuration_mammoth import MammothConfig
    from mammoth.hf_integration.to_hf.modeling_mammoth import MammothForConditionalGeneration, MammothPreTrainedModel

    AutoConfig.register("mammoth", MammothConfig)
    AutoModelForSeq2SeqLM.register(MammothConfig, MammothForConditionalGeneration)

    __all__ = [
        "MammothConfig",
        "MammothForConditionalGeneration",
        "MammothPreTrainedModel",
    ]
except ImportError:
    # HuggingFace not installed
    __all__ = []