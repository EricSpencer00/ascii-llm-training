"""Small causal transformer with row/column position embeddings."""
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from asciilm.data import EOS, MAX_COLS, MAX_LEN, PAD, PROMPT_LEN, ROWS, VOCAB_SIZE

Cache = Tuple[torch.Tensor, torch.Tensor]


@dataclass
class Config:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model))

    def forward(self, x: torch.Tensor, cache: Optional[Cache]) -> Tuple[torch.Tensor, Cache]:
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2)
                   for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        if cache is not None:  # single-token step: it may attend to everything cached
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.proj(att.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.norm2(x)), (k, v)


class AsciiLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(VOCAB_SIZE, cfg.d_model)
        self.prompt_pos = nn.Embedding(PROMPT_LEN, cfg.d_model)
        self.row = nn.Embedding(ROWS, cfg.d_model)
        self.col = nn.Embedding(MAX_COLS + 1, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, VOCAB_SIZE)
        for emb in (self.tok, self.prompt_pos, self.row, self.col):
            nn.init.normal_(emb.weight, std=0.02)

    def _positions(self, start: int, end: int, device) -> torch.Tensor:
        t = torch.arange(start, end, device=device)
        art = (t - PROMPT_LEN).clamp(min=0)
        return torch.where((t < PROMPT_LEN)[:, None],
                           self.prompt_pos(t.clamp(max=PROMPT_LEN - 1)),
                           self.row(art % ROWS) + self.col(art // ROWS))

    def forward(self, ids: torch.Tensor, caches: Optional[List[Cache]] = None):
        """Return (logits, caches). With caches, ids must be a single new token."""
        if caches is not None and ids.size(1) != 1:
            raise ValueError("cached decoding takes one token at a time")
        start = caches[0][0].size(2) if caches else 0
        x = self.tok(ids) + self._positions(start, start + ids.size(1), ids.device)
        new = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, caches[i] if caches else None)
            new.append(c)
        return self.head(self.norm(x)), new

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, temperature: float = 0.0,
                 generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Continue (B, PROMPT_LEN) prompts to <eos>. temperature 0 is greedy."""
        self.eval()
        out, caches, ids = [], None, prompts
        done = torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
        for _ in range(MAX_LEN - PROMPT_LEN):
            logits, caches = self(ids, caches)
            logits = logits[:, -1]
            if temperature > 0:
                probs = torch.softmax(logits / temperature, -1)
                nxt = torch.multinomial(probs, 1, generator=generator)[:, 0]
            else:
                nxt = logits.argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            out.append(nxt)
            done |= nxt == EOS
            if done.all():
                break
            ids = nxt[:, None]
        return torch.stack(out, 1)


def save(model: AsciiLM, path) -> None:
    torch.save({"config": asdict(model.cfg), "state": model.state_dict()}, path)


def load(path, device: str = "cpu") -> AsciiLM:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = AsciiLM(Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["state"])
    return model.eval()
