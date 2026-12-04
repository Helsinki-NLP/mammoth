"""Prepare Gemma3's tokenizer.json for use as a Mammoth vocabulary (saved as converted_vocab.json)."""
import json
import os
import tempfile

# Mammoth looks up its start/end markers by the names "<s>" / "</s>" (HFTokenizerVocab.specials).
# Gemma3 calls them "<bos>" (id 2) / "<eos>" (id 1), and uses "<s>" (203) / "</s>" (212) as plain
# text tokens. Swapping the names gives Mammoth Gemma3's real markers; ids, special flags and
# embedding rows are unchanged. Side effect: literal "<s>" / "</s>" in text now become the
# start/end markers, as with any Mammoth tokenizer.
NAME_SWAPS = [("<bos>", "<s>"), ("<eos>", "</s>")]


def _swap_names(data, a, b):
    vocab = data["model"]["vocab"]
    vocab[a], vocab[b] = vocab[b], vocab[a]
    for token in data.get("added_tokens", []):
        if token["content"] == a:
            token["content"] = b
        elif token["content"] == b:
            token["content"] = a


def _rename_in_post_processor(data, old, new):
    """The post-processor adds the start marker by name: keep it pointing at the same id."""
    post = data.get("post_processor")
    if not post or post.get("type") != "TemplateProcessing":
        return
    for key in ("single", "pair"):
        for piece in post.get(key, []):
            special = piece.get("SpecialToken")
            if special and special["id"] == old:
                special["id"] = new
    specials = post.get("special_tokens", {})
    if old in specials:
        entry = specials.pop(old)
        entry["id"] = new
        entry["tokens"] = [new if t == old else t for t in entry["tokens"]]
        specials[new] = entry


def prepare_text_only_tokenizer(hf_model_path, vocab_size):
    """Write a Mammoth-ready copy of the model's tokenizer.json to a temp file and return its path.

    1. Gemma3's tokenizer (shared with the multimodal models) has an ``<image_soft_token>`` at id
       ``vocab_size``, one past the text model's embedding matrix: tokens with ids >= vocab_size are
       removed so the vocabulary size matches the embeddings.
    2. The marker names are swapped (see NAME_SWAPS).
    """
    with open(os.path.join(hf_model_path, "tokenizer.json"), encoding="utf-8") as f:
        data = json.load(f)

    vocab = data["model"]["vocab"]
    for token in [tok for tok, idx in vocab.items() if idx >= vocab_size]:
        del vocab[token]
    if "added_tokens" in data:
        data["added_tokens"] = [t for t in data["added_tokens"] if t["id"] < vocab_size]

    for gemma_name, mammoth_name in NAME_SWAPS:
        if gemma_name in vocab and mammoth_name in vocab:
            _swap_names(data, gemma_name, mammoth_name)
            _rename_in_post_processor(data, gemma_name, mammoth_name)

    tmp_dir = tempfile.mkdtemp(prefix="mammoth_gemma3_tokenizer_")
    tmp_path = os.path.join(tmp_dir, "tokenizer.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return tmp_path
