"""Generate ASCII art for words with a trained checkpoint.

    python -m asciilm.generate hello world
    python -m asciilm.generate hello --temperature 1.0 --seed 3
"""
import argparse
from pathlib import Path

import torch

from asciilm.data import encode_prompt, is_heldout, render
from asciilm.evaluate import generate_art
from asciilm.model import load


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("words", nargs="+", help="1-8 lowercase letters each")
    ap.add_argument("--checkpoint", default="checkpoints/asciilm.pt")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for word in args.words:
        try:
            encode_prompt(word)
        except ValueError as e:
            ap.error(str(e))
    if not Path(args.checkpoint).exists():
        ap.error(f"no checkpoint at {args.checkpoint}; run `python -m asciilm.train` first")

    arts = generate_art(load(args.checkpoint, args.device), args.words, args.temperature, args.seed)
    for word, art in zip(args.words, arts):
        verdict = ("not a valid grid" if art is None
                   else "matches pyfiglet" if art == render(word) else "differs from pyfiglet")
        split = "held-out" if is_heldout(word) else "training"
        print(f"{word} ({split} side of the split): {verdict}")
        print(art if art is not None else "(no output)", end="\n\n")


if __name__ == "__main__":
    main()
