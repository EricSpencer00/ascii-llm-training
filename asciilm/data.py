"""Vocabulary, sequence layout and synthetic data for the ASCII art generator.

A training sequence is

    w o r d <pad>... <sep> | art, column by column, top to bottom | <eos>

The prompt is padded to a fixed length, so every art token has a known
(row, column). Art is serialised column-major because a letter's glyph is then
one contiguous run of tokens; in row-major order it is scattered over six lines.
"""
import hashlib
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from pyfiglet import Figlet

LETTERS = "abcdefghijklmnopqrstuvwxyz"
PAD, SEP, EOS = 0, 1, 2
N_SPECIAL = 3
VOCAB_SIZE = N_SPECIAL + 95  # specials + printable ASCII (0x20-0x7e)

FONT = "standard"
ROWS = 6
MAX_WORD = 8
PROMPT_LEN = MAX_WORD + 1  # padded word + <sep>
MAX_COLS = 96  # the widest 8-letter word is narrower than this
MAX_LEN = PROMPT_LEN + ROWS * MAX_COLS + 1

# pyfiglet wraps at 80 columns by default, which would silently produce 12 rows.
_FIGLET = Figlet(font=FONT, width=1000)


def char_id(ch: str) -> int:
    code = ord(ch)
    if not 0x20 <= code <= 0x7E:
        raise ValueError(f"not printable ASCII: {ch!r}")
    return code - 0x20 + N_SPECIAL


def id_char(i: int) -> str:
    return chr(i - N_SPECIAL + 0x20)


def render(word: str) -> str:
    """Ground-truth art: ROWS lines of equal length."""
    return _FIGLET.renderText(word).rstrip("\n")


def encode_prompt(word: str) -> List[int]:
    if not 1 <= len(word) <= MAX_WORD or any(c not in LETTERS for c in word):
        raise ValueError(f"word must be 1-{MAX_WORD} lowercase letters a-z, got {word!r}")
    return [char_id(c) for c in word] + [PAD] * (MAX_WORD - len(word)) + [SEP]


def encode_art(art: str) -> List[int]:
    lines = art.split("\n")
    if len(lines) != ROWS or len({len(line) for line in lines}) != 1:
        raise ValueError(f"art must be a {ROWS}-row rectangle")
    return [char_id(ch) for column in zip(*lines) for ch in column] + [EOS]


def decode_art(ids: Sequence[int]) -> Optional[str]:
    """Inverse of encode_art. None if ids is not a complete, well-formed grid."""
    ids = list(ids)
    if EOS not in ids:
        return None
    ids = ids[: ids.index(EOS)]
    if not ids or len(ids) % ROWS or min(ids) < N_SPECIAL:
        return None
    return "\n".join("".join(id_char(i) for i in ids[r::ROWS]) for r in range(ROWS))


def is_heldout(word: str) -> bool:
    """Stable ~10% split keyed on the word itself, so it cannot leak across runs.

    Single letters are always training data: there are only 26 of them.
    """
    return len(word) > 1 and hashlib.sha1(word.encode()).digest()[0] < 26


def _random_word(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(LETTERS) for _ in range(length))


def training_words(n: int, seed: int) -> List[str]:
    """n random non-held-out words of 1-8 letters.

    Length is drawn in proportion to itself: long words are the hard case,
    because the model has to keep track of which letter it is drawing.
    """
    rng = random.Random(seed)
    lengths = range(1, MAX_WORD + 1)
    words: List[str] = []
    while len(words) < n:
        word = _random_word(rng, rng.choices(lengths, weights=lengths)[0])
        if not is_heldout(word):
            words.append(word)
    return words


def heldout_words(n: int, seed: int) -> List[str]:
    """n distinct held-out words, length uniform over 2-8 letters."""
    rng = random.Random(seed)
    words: Dict[str, None] = {}  # an ordered set
    while len(words) < n:
        word = _random_word(rng, rng.randint(2, MAX_WORD))
        if is_heldout(word):
            words[word] = None
    return list(words)


def encode_example(word: str) -> List[int]:
    return encode_prompt(word) + encode_art(render(word))


def collate(seqs: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Next-token inputs/targets. Prompt and padding targets are PAD (ignored)."""
    width = max(map(len, seqs))
    batch = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for i, seq in enumerate(seqs):
        batch[i, : len(seq)] = torch.tensor(seq)
    x, y = batch[:, :-1], batch[:, 1:].clone()
    y[:, : PROMPT_LEN - 1] = PAD
    return x, y
