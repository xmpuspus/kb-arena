"""Shared tokenizer - tiktoken cl100k_base for accurate BPE token counting."""

from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    # Loading the separate vocabulary can fetch public bytes. Offline entry
    # points that do not tokenize with this codec must not trigger it at import.
    return tiktoken.get_encoding("cl100k_base")


def tokenize(text: str) -> list[int]:
    """Return BPE token IDs for accurate chunk sizing."""
    return _encoding().encode(text)


def detokenize(tokens: list[int]) -> str:
    """Decode token IDs back to text."""
    return _encoding().decode(tokens)


def token_count(text: str) -> int:
    """Count BPE tokens in text."""
    return len(_encoding().encode(text))
