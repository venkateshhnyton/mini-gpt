"""Corpus loading, train/validation splitting, and sliding-window causal LM datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import EOS_ID, encode_text, get_tokenizer

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "the_verdict.txt"
MAX_CORPUS_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Corpus not found: {p}")
    if p.stat().st_size > MAX_CORPUS_BYTES:
        raise ValueError(f"Corpus exceeds the {MAX_CORPUS_BYTES // (1024*1024)} MB limit")
    return p.read_text(encoding="utf-8")


def split_corpus(text: str, train_ratio: float = 0.9, by_tokens: bool = False,
                 tokenizer: tiktoken.Encoding | None = None) -> tuple[str, str]:
    """Split into train/val. `by_tokens=False` reproduces the notebook's character split."""
    if not 0.5 <= train_ratio < 1.0:
        raise ValueError("train_ratio must be in [0.5, 1.0)")
    if by_tokens:
        tok = tokenizer or get_tokenizer()
        ids = encode_text(text, tok)
        cut = int(train_ratio * len(ids))
        return tok.decode(ids[:cut]), tok.decode(ids[cut:])
    cut = int(train_ratio * len(text))
    return text[:cut], text[cut:]


class GPTDataset(Dataset):
    """Sliding-window next-token dataset stored as contiguous tensors."""

    def __init__(self, text: str, max_length: int, stride: int,
                 tokenizer: tiktoken.Encoding | None = None,
                 add_eos: bool = False):
        if max_length < 2:
            raise ValueError("max_length must be >= 2")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        ids = encode_text(text, tokenizer)
        if add_eos:
            ids.append(EOS_ID)
        if len(ids) <= max_length:
            raise ValueError(
                f"Not enough tokens ({len(ids)}) for context length {max_length}"
            )
        starts = list(range(0, len(ids) - max_length, stride))
        self.inputs = torch.stack([torch.tensor(ids[i:i + max_length], dtype=torch.long) for i in starts])
        self.targets = torch.stack(
            [torch.tensor(ids[i + 1:i + max_length + 1], dtype=torch.long) for i in starts]
        )

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


def create_dataloader(
    text: str,
    max_length: int = 256,
    stride: int | None = None,
    batch_size: int = 2,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    seed: int = 42,
    tokenizer: tiktoken.Encoding | None = None,
    add_eos: bool = False,
) -> DataLoader:
    stride = max_length if stride is None else stride
    dataset = GPTDataset(text, max_length, stride, tokenizer, add_eos)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        generator=generator,
    )


def build_dataloaders(
    corpus: str,
    max_length: int = 256,
    stride: int | None = None,
    batch_size: int = 2,
    train_ratio: float = 0.9,
    split_by_tokens: bool = False,
    seed: int = 42,
    tokenizer: tiktoken.Encoding | None = None,
) -> dict[str, Any]:
    tok = tokenizer or get_tokenizer()
    train_text, val_text = split_corpus(corpus, train_ratio, split_by_tokens, tok)
    stride = max_length if stride is None else stride
    train_loader = create_dataloader(
        train_text, max_length, stride, batch_size, True, True, 0, seed, tok
    )
    val_loader = create_dataloader(
        val_text, max_length, stride, batch_size, False, False, 0, seed, tok
    )
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "train_tokens": len(encode_text(train_text, tok)),
        "val_tokens": len(encode_text(val_text, tok)),
        "train_windows": len(train_loader.dataset),
        "val_windows": len(val_loader.dataset),
        "train_batches": len(train_loader),
        "val_batches": len(val_loader),
    }
