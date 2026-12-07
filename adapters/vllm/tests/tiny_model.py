"""A throwaway local checkpoint directory: config and tokenizer, no weights.

Enough for vLLM to build a real `VllmConfig`, renderer and tokenizer, so the
adapter is exercised through real `AsyncLLM` code. Nothing here runs a model.
"""

from __future__ import annotations

import string
from pathlib import Path

BOS_ID = 0
EOS_ID = 1


def make_tiny_checkpoint(path: Path) -> Path:
    """Write a char-level tokenizer and a Llama config to `path`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    vocab = {"<bos>": BOS_ID, "<eos>": EOS_ID}
    for char in string.ascii_lowercase + string.digits + " .,!?":
        vocab[char] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<eos>",
    )
    fast.save_pretrained(path)
    LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        architectures=["LlamaForCausalLM"],
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
    ).save_pretrained(path)
    return path
