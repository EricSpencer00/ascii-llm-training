"""Generator tests: data round trips, causality, cached decoding, real learning."""
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyfiglet")

from asciilm.data import (EOS, LETTERS, MAX_COLS, MAX_WORD, PAD, PROMPT_LEN, ROWS, char_id, collate,
                          decode_art, encode_art, encode_example, encode_prompt, heldout_words, is_heldout,
                          render, training_words)
from asciilm.evaluate import evaluate, generate_art
from asciilm.model import AsciiLM, Config, load, save
from asciilm.train import train

REPO = Path(__file__).resolve().parent.parent
TINY = Config(d_model=32, n_heads=2, n_layers=2)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return AsciiLM(TINY).eval()


def test_art_round_trips_and_is_column_major():
    for word in training_words(50, seed=0):
        assert decode_art(encode_art(render(word))) == render(word)
    lines = render("hi").split("\n")
    assert encode_art(render("hi"))[:ROWS] == [char_id(line[0]) for line in lines]


def test_widest_words_fit_the_column_table():
    for c in LETTERS:
        lines = render(c * MAX_WORD).split("\n")
        assert len(lines) == ROWS and len(lines[0]) <= MAX_COLS


@pytest.mark.parametrize("ids", [
    [],
    [char_id("a")] * ROWS,                  # never terminated
    [EOS],                                  # empty grid
    [char_id("a")] * (ROWS + 1) + [EOS],    # ragged
    [PAD] * ROWS + [EOS],                   # special token inside the art
])
def test_decode_art_rejects_malformed(ids):
    assert decode_art(ids) is None


@pytest.mark.parametrize("word", ["", "a" * (MAX_WORD + 1), "Hello", "a b", "é"])
def test_encode_prompt_rejects_unsupported_words(word):
    with pytest.raises(ValueError):
        encode_prompt(word)


def test_split_is_disjoint_and_roughly_ten_percent():
    train_words = set(training_words(2000, seed=0))
    held = set(heldout_words(200, seed=0))
    assert len(held) == 200
    assert not train_words & held
    assert not any(map(is_heldout, LETTERS))  # single letters are always trained on
    everything = [a + b + c for a in LETTERS for b in LETTERS for c in LETTERS]
    assert 0.08 < sum(map(is_heldout, everything)) / len(everything) < 0.12


def test_loss_targets_cover_exactly_the_art_and_eos():
    seqs = [encode_example("hi"), encode_example("wombat")]
    _, y = collate(seqs)
    for seq, row in zip(seqs, y.tolist()):
        assert [t for t in row if t != PAD] == seq[PROMPT_LEN:]


def test_model_is_causal():
    model = tiny_model()
    ids = torch.tensor([encode_example("cat")])
    changed = ids.clone()
    changed[0, 30:] = char_id("#")
    with torch.no_grad():
        a, b = model(ids)[0], model(changed)[0]
    torch.testing.assert_close(a[:, :30], b[:, :30])
    assert not torch.allclose(a[:, 30:], b[:, 30:])


def test_cached_decoding_matches_full_forward():
    model = tiny_model()
    ids = torch.tensor([encode_example("dog")])
    with torch.no_grad():
        full, _ = model(ids)
        logits, caches = model(ids[:, :PROMPT_LEN])
        steps = [logits]
        for t in range(PROMPT_LEN, ids.size(1)):
            logits, caches = model(ids[:, t:t + 1], caches)
            steps.append(logits)
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-4, rtol=1e-4)


def test_checkpoint_round_trip(tmp_path):
    model = tiny_model()
    save(model, tmp_path / "m.pt")
    ids = torch.tensor([encode_example("fox")])
    with torch.no_grad():
        torch.testing.assert_close(load(tmp_path / "m.pt")(ids)[0], model(ids)[0])


def test_sampling_is_reproducible_per_seed():
    model = tiny_model()
    prompts = torch.tensor([encode_prompt("cat")])
    a, b, c = (model.generate(prompts, 1.0, torch.Generator().manual_seed(s)) for s in (1, 1, 2))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_training_learns_to_generate_exact_art():
    """End to end: an untrained model scores 0; a short run draws words exactly."""
    words = training_words(4, seed=0)  # the set train() will draw
    assert evaluate(tiny_model(), words)["exact"] == 0
    model = train(Config(d_model=64, n_heads=2, n_layers=2), steps=300, num_words=4,
                  batch_size=4, lr=3e-3, log_every=1000)
    assert evaluate(model, words)["exact"] == 1.0
    assert generate_art(model, words) == [render(w) for w in words]


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", *args], cwd=REPO, capture_output=True, text=True)


def test_cli_train_then_generate(tmp_path):
    ckpt = str(tmp_path / "m.pt")
    r = run_cli("asciilm.train", "--steps", "2", "--num-words", "40", "--eval-words", "2",
                "--d-model", "16", "--heads", "2", "--layers", "1", "--out", ckpt)
    assert r.returncode == 0, r.stderr
    assert "exact" in r.stdout
    r = run_cli("asciilm.generate", "hi", "--checkpoint", ckpt)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("hi (")


def test_cli_errors_are_readable(tmp_path):
    r = run_cli("asciilm.generate", "hi", "--checkpoint", str(tmp_path / "missing.pt"))
    assert r.returncode == 2 and "asciilm.train" in r.stderr
    r = run_cli("asciilm.generate", "Hello!")
    assert r.returncode == 2 and "lowercase" in r.stderr
