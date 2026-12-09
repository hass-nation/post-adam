"""
Corpus fetch/cache + BPE tokenizer training for the GPT testbed.

Downloads a handful of public-domain books (via raw.githubusercontent.com
GITenberg mirrors), strips Project Gutenberg boilerplate, trains a
byte-level BPE tokenizer at the configured vocab size, and caches
everything under `.cache/post_adam/` (gitignored) so repeat sweep runs
pay the cost once. Falls back to a synthetic token stream if the corpus
can't be fetched (e.g. no network), so training/sanity scripts never hard-fail.
"""
import os
import re

import numpy as np
import requests

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "post_adam")

_BOOKS = [
    ("Pride-and-Prejudice_1342", "1342"),
    ("Frankenstein_84", "84"),
    ("Dracula_345", "345"),
    ("A-Tale-of-Two-Cities_98", "98"),
    ("The-Adventures-of-Sherlock-Holmes_1661", "1661"),
    ("War-and-Peace_2600", "2600"),
    ("Jane-Eyre_1260", "1260"),
    ("Great-Expectations_1400", "1400"),
]
_URL_TMPL = "https://raw.githubusercontent.com/GITenberg/{name}/master/{gid}.txt"

_GUTENBERG_START_RE = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_GUTENBERG_END_RE = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*", re.IGNORECASE | re.DOTALL)


def _strip_gutenberg_boilerplate(text: str) -> str:
    m = _GUTENBERG_START_RE.search(text)
    if m:
        text = text[m.end():]
    m = _GUTENBERG_END_RE.search(text)
    if m:
        text = text[: m.start()]
    return text.strip()


def _download_corpus(cache_dir: str) -> str:
    raw_path = os.path.join(cache_dir, "corpus.txt")
    if os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8") as f:
            return f.read()

    texts = []
    for name, gid in _BOOKS:
        url = _URL_TMPL.format(name=name, gid=gid)
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        texts.append(_strip_gutenberg_boilerplate(resp.text))

    full_text = "\n\n".join(texts)
    os.makedirs(cache_dir, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    return full_text


def _synthetic_corpus(n_chars: int = 2_000_000) -> str:
    """Deterministic fallback text stream if the real corpus can't be fetched."""
    rng = np.random.default_rng(0)
    vocab = list("abcdefghijklmnopqrstuvwxyz ,.\n")
    words = []
    total = 0
    while total < n_chars:
        word_len = int(rng.integers(2, 9))
        word = "".join(vocab[i] for i in rng.integers(0, 26, size=word_len))
        words.append(word)
        total += word_len + 1
    return " ".join(words)


def get_corpus_text(cache_dir: str = CACHE_DIR) -> str:
    try:
        return _download_corpus(cache_dir)
    except Exception as e:
        print(f"[data] Corpus download failed ({e}); using synthetic fallback corpus.")
        return _synthetic_corpus()


def get_or_train_tokenizer(text: str, vocab_size: int, cache_dir: str = CACHE_DIR):
    from tokenizers import ByteLevelBPETokenizer

    tok_path = os.path.join(cache_dir, f"bpe_tokenizer_v{vocab_size}.json")
    if os.path.exists(tok_path):
        return _load_tokenizer(tok_path)

    tmp_path = os.path.join(cache_dir, "_tokenizer_train_text.txt")
    os.makedirs(cache_dir, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[tmp_path],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )
    tokenizer.save(tok_path)
    os.remove(tmp_path)
    return tokenizer


def _load_tokenizer(tok_path: str):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(tok_path)


def _encode(tokenizer, text: str) -> np.ndarray:
    # Works for both tokenizers.Tokenizer and ByteLevelBPETokenizer instances.
    enc = tokenizer.encode(text)
    ids = enc.ids
    return np.array(ids, dtype=np.uint16)


def get_train_val_data(vocab_size: int, cache_dir: str = CACHE_DIR, val_fraction: float = 0.1):
    """Returns (train_ids, val_ids) as uint16 numpy arrays, caching tokenized
    binaries under cache_dir so repeat sweep runs skip re-tokenizing."""
    train_bin = os.path.join(cache_dir, f"train_v{vocab_size}.bin")
    val_bin = os.path.join(cache_dir, f"val_v{vocab_size}.bin")

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        train_ids = np.fromfile(train_bin, dtype=np.uint16)
        val_ids = np.fromfile(val_bin, dtype=np.uint16)
        return train_ids, val_ids

    text = get_corpus_text(cache_dir)
    tokenizer = get_or_train_tokenizer(text, vocab_size, cache_dir)
    ids = _encode(tokenizer, text)

    n_val = int(len(ids) * val_fraction)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]

    os.makedirs(cache_dir, exist_ok=True)
    train_ids.tofile(train_bin)
    val_ids.tofile(val_bin)
    return train_ids, val_ids
