"""Prompts and answers.

Every model reads a prompt through its own chat template, and the answer is plain text that all models share. An
answer ends with the model's end-of-turn token. Answer token IDs are always the encoding of the text alone, so the
same text gives the same IDs whatever the prompt is.
"""
import unicodedata
from functools import lru_cache

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from .config import local

# Some templates print today's date. A fixed one keeps the prompts of every run identical.
TEMPLATE_DATE = "26 Jul 2024"

# The chat template of these models closes an answer with a token that their settings do not declare as an end token.
END_TOKENS = {"vukien2301/llama-3.2-1b-deita-sft-student": "<|eot_id|>"}


@lru_cache(maxsize=None)
def tokenizer(name):
    tok = AutoTokenizer.from_pretrained(local(name))
    if name in END_TOKENS:
        tok.eos_token = END_TOKENS[name]
    if tok.eos_token_id is None:
        raise ValueError(f"{name} defines no end-of-answer token")
    return tok


@lru_cache(maxsize=None)
def stop_ids(name):
    """Every token that ends an answer: the tokenizer's EOS and the EOS tokens of the model and generation settings."""
    ids = {tokenizer(name).eos_token_id}
    for source in (AutoConfig, GenerationConfig):
        try:
            extra = source.from_pretrained(local(name)).eos_token_id
        except OSError:
            continue
        ids |= set(extra if isinstance(extra, (list, tuple)) else [extra] if extra is not None else [])
    return tuple(sorted(ids))


def normal(text):
    """Both tokenizers must see the same characters. Qwen's tokenizer applies NFC, Llama's does not."""
    return unicodedata.normalize("NFC", text)


def prompt_ids(tok, text):
    if not tok.chat_template:
        raise ValueError(f"{tok.name_or_path} has no chat template")
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                   date_string=TEMPLATE_DATE)


def answer_ids(tok, text):
    return tok.encode(text, add_special_tokens=False)+[tok.eos_token_id]


def cut(ids, limit):
    """The first limit tokens of an answer. A cut answer has no end token, because its text is not finished."""
    return ids[:limit]


@lru_cache(maxsize=None)
def control_ids(tok):
    """Every ID outside the ordinary vocabulary. Besides the special tokens these are the other added tokens, such as
    Qwen's <tool_call>: the tokenizer matches them inside plain text too, and they stand for no bytes of it."""
    return frozenset(tok.all_special_ids) | frozenset(tok.get_added_vocab().values())


def spells_control(tok, text):
    """True if the text would produce a control token, which a model must never read inside plain text."""
    return not control_ids(tok).isdisjoint(tok.encode(text, add_special_tokens=False))


def padded(sequences, pad, device):
    """Right-padded IDs. Padding never reaches an earlier position in a causal model."""
    import torch
    width = max(map(len, sequences))
    return torch.tensor([s+[pad]*(width-len(s)) for s in sequences], device=device)


def packs(items, size, budget, width=1):
    """Group items of similar size so that no padded batch exceeds the token budget. width sequences belong to one
    item."""
    group, longest = [], 0
    for item in sorted(items, key=size, reverse=True):
        longest = max(longest, size(item))
        if group and longest*width*(len(group)+1) > budget:
            yield group
            group, longest = [], size(item)
        group.append(item)
    if group:
        yield group
