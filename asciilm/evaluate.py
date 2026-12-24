"""Score greedy generations against pyfiglet on held-out words.

    python -m asciilm.evaluate --checkpoint checkpoints/asciilm.pt
"""
import argparse
import json
from typing import Dict, List, Sequence

import torch

from asciilm.data import decode_art, encode_prompt, heldout_words, render
from asciilm.model import AsciiLM, load

EVAL_SEED = 2024


def generate_art(model: AsciiLM, words: Sequence[str], temperature: float = 0.0,
                 seed: int = 0) -> List[str | None]:
    """One entry per word; None where the model did not emit a valid grid."""
    device = next(model.parameters()).device
    prompts = torch.tensor([encode_prompt(w) for w in words], device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    return [decode_art(ids) for ids in model.generate(prompts, temperature, gen).tolist()]


def evaluate(model: AsciiLM, words: Sequence[str], batch_size: int = 128) -> Dict:
    """well_formed: complete 6-row grid. exact: identical to pyfiglet's output."""
    words = sorted(words, key=len)  # similar lengths finish decoding together
    arts: List[str | None] = []
    for i in range(0, len(words), batch_size):
        arts += generate_art(model, words[i:i + batch_size])
    exact = [art == render(w) for w, art in zip(words, arts)]
    by_len = {}
    for n in sorted({len(w) for w in words}):
        hits = [e for w, e in zip(words, exact) if len(w) == n]
        by_len[n] = {"n": len(hits), "exact": sum(hits) / len(hits)}
    return {
        "n": len(words),
        "well_formed": sum(a is not None for a in arts) / len(words),
        "exact": sum(exact) / len(words),
        "exact_by_length": by_len,
        "failures": [w for w, e in zip(words, exact) if not e][:20],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default="checkpoints/asciilm.pt")
    ap.add_argument("--num-words", type=int, default=500)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    words = heldout_words(args.num_words, args.seed)
    print(json.dumps(evaluate(load(args.checkpoint, args.device), words), indent=2))


if __name__ == "__main__":
    main()
