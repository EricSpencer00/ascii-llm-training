"""Train the ASCII art generator from scratch.

    python -m asciilm.train                 # full run, CPU is enough
    python -m asciilm.train --steps 20 --num-words 200 --eval-words 20   # smoke
"""
import argparse
import random
import time
from pathlib import Path
from typing import Iterator, List

import torch
import torch.nn.functional as F

from asciilm.data import PAD, collate, encode_example, heldout_words, training_words
from asciilm.evaluate import EVAL_SEED, evaluate
from asciilm.model import AsciiLM, Config, save


def batches(seqs: List[List[int]], batch_size: int, rng: random.Random) -> Iterator:
    """Endless shuffled batches of similar-length sequences (less padding)."""
    while True:
        order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]) // 24, rng.random()))
        chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        rng.shuffle(chunks)
        for chunk in chunks:
            yield collate([seqs[i] for i in chunk])


def loss_fn(model: AsciiLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=PAD)


def train(cfg: Config, steps: int, num_words: int, batch_size: int = 32, lr: float = 2e-3,
          seed: int = 0, device: str = "cpu", log_every: int = 100) -> AsciiLM:
    torch.manual_seed(seed)
    seqs = [encode_example(w) for w in training_words(num_words, seed)]
    val = [encode_example(w) for w in heldout_words(64, EVAL_SEED + 1)]
    val_x, val_y = (t.to(device) for t in collate(val))

    model = AsciiLM(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(seqs)} training words, {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    stream = batches(seqs, batch_size, random.Random(seed))

    start = time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y = next(stream)
        loss = loss_fn(model, x.to(device), y.to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % log_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model, val_x, val_y).item()
            print(f"step {step:5d}  train_loss {loss.item():.4f}  "
                  f"heldout_loss {val_loss:.4f}  {time.time() - start:.0f}s", flush=True)
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="checkpoints/asciilm.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--num-words", type=int, default=40000)
    ap.add_argument("--eval-words", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=Config.d_model)
    ap.add_argument("--heads", type=int, default=Config.n_heads)
    ap.add_argument("--layers", type=int, default=Config.n_layers)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = Config(args.d_model, args.heads, args.layers)
    model = train(cfg, args.steps, args.num_words, args.batch_size, args.lr, args.seed, args.device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(model, out)
    print(f"saved {out}", flush=True)
    m = evaluate(model, heldout_words(args.eval_words, EVAL_SEED))
    print(f"held-out words: {m['n']}  well_formed {m['well_formed']:.3f}  exact {m['exact']:.3f}")


if __name__ == "__main__":
    main()
