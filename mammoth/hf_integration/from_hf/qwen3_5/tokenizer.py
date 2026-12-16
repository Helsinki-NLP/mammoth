"""Prepare Qwen3.5's tokenizer.json for use as a Mammoth vocabulary (saved as converted_vocab.json).

Mammoth finds its markers by name: start "<s>", end "</s>", padding "<pad>", unknown "<unk>"
(HFTokenizerVocab.specials). Qwen3.5 has none of them. Its only marker is "<|endoftext|>" (end of
document, also used as padding), and it has no start marker. So:

- "<|endoftext|>" is renamed "</s>": the end marker keeps Qwen's id.
- Tokens that only tokenizer_config.json lists (its added_tokens_decoder: audio and TTS markers, and on
  older Hub versions <think>/<tool_response>) are added to the copy under their own names, so Mammoth
  reads them as transformers does and no marker takes their rows.
- "<s>", "<pad>", "<unk>" get embedding rows that no Qwen token uses (the embedding has more rows than
  the tokenizer has tokens). They must be separate ids: padding is ignored in the loss, so it can't be
  the end marker, and one id can only have one name. The converter copies the "<|endoftext|>" input
  embedding into the "<s>" row, so the model starts every sentence the way it saw documents start in
  pretraining (after "<|endoftext|>").
- The remaining unused rows get placeholder names, so the vocabulary covers every embedding row.

Side effect: the literal text "<s>", "</s>", "<pad>" or "<unk>" in data is read as a marker, as with
every Mammoth tokenizer.
"""
import json
import os
import tempfile
from dataclasses import dataclass

QWEN_END = "<|endoftext|>"


@dataclass
class PreparedTokenizer:
    path: str
    bos_id: int
    eos_id: int
    pad_id: int
    unk_id: int


def _added_token(token_id, content):
    return {
        "id": token_id, "content": content, "single_word": False, "lstrip": False, "rstrip": False,
        "normalized": False, "special": True,
    }


def _add_config_only_tokens(hf_model_path, data):
    """Add to ``data`` (tokenizer.json) the tokens that only tokenizer_config.json defines.

    transformers' tokenizer includes them (added_tokens_decoder), the tokenizers library reading
    tokenizer.json alone does not; without them a marker could take a row Qwen gives to a real token.
    """
    config_path = os.path.join(hf_model_path, "tokenizer_config.json")
    if not os.path.exists(config_path):
        return
    with open(config_path, encoding="utf-8") as f:
        config_tokens = json.load(f).get("added_tokens_decoder", {})
    vocab = data["model"]["vocab"]
    by_id = {t["id"]: t["content"] for t in data["added_tokens"]}
    by_id.update({token_id: name for name, token_id in vocab.items() if token_id not in by_id})
    for key, token in sorted(config_tokens.items(), key=lambda kv: int(kv[0])):
        token_id, content = int(key), token["content"]
        if token_id in by_id:
            if by_id[token_id] != content:
                raise ValueError(
                    f"Token id {token_id} is {by_id[token_id]!r} in tokenizer.json but {content!r} in "
                    "tokenizer_config.json."
                )
            continue
        entry = {k: token.get(k, False) for k in ("single_word", "lstrip", "rstrip", "normalized", "special")}
        data["added_tokens"].append({"id": token_id, "content": content, **entry})
        by_id[token_id] = content


def prepare_tokenizer(hf_model_path, vocab_size):
    """Write a Mammoth-ready copy of the model's tokenizer.json to a temp file.

    vocab_size: number of embedding rows (``text_config.vocab_size``).
    """
    with open(os.path.join(hf_model_path, "tokenizer.json"), encoding="utf-8") as f:
        data = json.load(f)

    added = data["added_tokens"]
    _add_config_only_tokens(hf_model_path, data)
    used_ids = set(data["model"]["vocab"].values()) | {t["id"] for t in added}
    if max(used_ids) >= vocab_size:
        raise ValueError(f"Tokenizer has ids up to {max(used_ids)}, but the model has only {vocab_size} rows.")
    names = set(data["model"]["vocab"]) | {t["content"] for t in added}
    for name in ("<s>", "</s>", "<pad>", "<unk>"):
        if name in names:
            raise ValueError(f"Tokenizer already has {name!r}; expected a Qwen3.5 tokenizer without it.")

    end = [t for t in added if t["content"] == QWEN_END]
    if len(end) != 1:
        raise ValueError(f"Expected one {QWEN_END!r} token in the tokenizer, found {len(end)}.")
    end[0]["content"] = "</s>"
    eos_id = end[0]["id"]

    free_ids = [i for i in range(vocab_size) if i not in used_ids]
    if len(free_ids) < 3:
        raise ValueError(f"Need 3 unused embedding rows for <s>, <pad>, <unk>; found {len(free_ids)}.")
    bos_id, pad_id, unk_id = free_ids[:3]
    added.extend([_added_token(bos_id, "<s>"), _added_token(pad_id, "<pad>"), _added_token(unk_id, "<unk>")])
    added.extend(_added_token(i, f"<|mammoth_unused_{i}|>") for i in free_ids[3:])

    tmp_dir = tempfile.mkdtemp(prefix="mammoth_qwen3_5_tokenizer_")
    path = os.path.join(tmp_dir, "tokenizer.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return PreparedTokenizer(path=path, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, unk_id=unk_id)
