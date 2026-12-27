"""GPT-2 BPE tokenizer wrapper with exact token-boundary inspection."""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

VOCAB_SIZE = 50257
EOS_TOKEN = "<|endoftext|>"
EOS_ID = 50256


def get_tokenizer(name: str = "gpt2") -> tiktoken.Encoding:
    if name != "gpt2":
        raise ValueError(f"Only the project's 'gpt2' tokenizer is supported (got '{name}')")
    return tiktoken.get_encoding(name)


@dataclass(frozen=True)
class TokenSpan:
    index: int
    id: int
    piece: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int


def inspect_tokens(text: str, tokenizer: tiktoken.Encoding | None = None) -> dict:
    """Encode `text` and return exact token IDs, pieces, and original-text boundaries.

    Byte offsets are exact (BPE operates on UTF-8 bytes); character offsets are derived by
    mapping byte positions into the original string, snapping to the nearest valid char edge
    when a token ends inside a multi-byte UTF-8 character.
    """
    tok = tokenizer or get_tokenizer()
    ids = tok.encode(text, allowed_special={EOS_TOKEN})
    raw = text.encode("utf-8")
    byte_to_char = [0] * (len(raw) + 1)
    byte_pos = 0
    for char_idx, ch in enumerate(text):
        for _ in range(len(ch.encode("utf-8"))):
            byte_to_char[byte_pos] = char_idx
            byte_pos += 1
    byte_to_char[len(raw)] = len(text)

    tokens: list[TokenSpan] = []
    cursor = 0
    for idx, tid in enumerate(ids):
        piece_bytes = tok.decode_single_token_bytes(tid)
        start = cursor
        end = min(cursor + len(piece_bytes), len(raw))
        cursor = end
        piece = piece_bytes.decode("utf-8", errors="replace")
        tokens.append(TokenSpan(
            index=idx,
            id=tid,
            piece=piece,
            char_start=byte_to_char[start],
            char_end=byte_to_char[end],
            byte_start=start,
            byte_end=end,
        ))
    return {
        "text": text,
        "token_count": len(ids),
        "character_count": len(text),
        "byte_count": len(raw),
        "token_ids": ids,
        "tokens": [t.__dict__ for t in tokens],
        "decoded": tok.decode(ids),
        "vocab_size": tok.n_vocab,
    }


def encode_text(text: str, tokenizer: tiktoken.Encoding | None = None) -> list[int]:
    return (tokenizer or get_tokenizer()).encode(text, allowed_special={EOS_TOKEN})


def decode_ids(ids: list[int], tokenizer: tiktoken.Encoding | None = None) -> str:
    return (tokenizer or get_tokenizer()).decode(ids)
