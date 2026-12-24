# ASCII LLM Training

Two things live here:

- **`asciilm/`**: a small character-level transformer, trained from scratch on
  a CPU in minutes, that generates FIGlet-style ASCII art from a word. Start
  here if you want to train something and see it generate.
- **`asciiart/` and `rlvr/`**: a research testbed for image-to-ASCII rendering
  and for training LLMs against a renderer-based verifier.

## Train a generator end to end

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m asciilm.train                  # writes checkpoints/asciilm.pt
python -m asciilm.generate hello world   # demo
python -m asciilm.evaluate               # score on held-out words
```

The default run is 3,000 steps of a 0.63M-parameter model and took about 10
minutes on a 4-core CPU. On 500 held-out words it scored:

| word length | words | exact match |
|---|---|---|
| 2-4 | 190 | 100% |
| 5-7 | 229 | 98.7% |
| 8 | 81 | 92.6% |
| **all** | **500** | **98.2%** |

All 500 outputs were well-formed grids. This is one training seed; expect small
differences on other seeds and hardware. `pixel` is a held-out word:

```
$ python -m asciilm.generate pixel
pixel (held-out side of the split): matches pyfiglet
       _          _
 _ __ (_)_  _____| |
| '_ \| \ \/ / _ \ |
| |_) | |>  <  __/ |
| .__/|_/_/\_\___|_|
|_|
```

**How it works.** Training data is synthesised on the fly: random 1-8 letter
strings (skewed towards long ones, which are harder) rendered by `pyfiglet` in the `standard` font. The model reads the word
and emits the art one character at a time, *column by column*, so each letter's
glyph is a contiguous run of tokens rather than being scattered over six lines.
Row and column embeddings give it the grid position. About 10% of words,
chosen by a hash of the word, are never trained on.

**What the metric means.** `pyfiglet` gives the exact right answer, so *exact*
counts a generation only if every character matches. *Well-formed* only requires
a complete six-row grid.

**Where it fails.** Mistakes come from losing its place in the word and skipping
or repeating a letter. The worst case is one letter repeated eight times
(`aaaaaaaa`): only 9 of those 26 words come out exactly right.

**What it does not do.** It learns one font, lowercase a-z, up to 8 letters. It
is a from-scratch demonstration that a small model can learn this grid format,
not a prompt-to-picture model, and `pyfiglet` itself does the same job
perfectly. Checkpoints are not committed; train one first.

## The research testbed

Two different problems both produce ASCII art, and get conflated more often
than they should:

1. **Image to ASCII is deterministic rendering.** Given an image and a
   target grid size, there is a well-defined mapping to characters. This is a
   solved problem with known techniques (luminance ramps, structure-aware
   glyph matching, edge detection). No model is required.
2. **Prompt to ASCII by an LLM is unsolved, and current LLMs are bad at it.**
   Byte-pair encoding destroys the character grid, transformers have no 2D
   receptive field over the output, autoregressive left-to-right generation
   is the wrong generation order for a raster, and there has been no
   differentiable or checkable reward to train against. Existing SFT corpora
   (e.g. the ~140k-example HF ASCII-art dataset) just imitate the output of
   `ascii-image-converter`, so a model trained on them learns to imitate a
   renderer instead of learning to render.

The correct decomposition of "turn a prompt into ASCII art" is: prompt to
generative image model, then image to ASCII via the deterministic converter
in problem 1. What is actually worth researching is the middle ground: ASCII
grids have checkable structure (fixed width, fixed charset, and a target
image to compare against), so they support a real verifier. That verifier
enables constrained decoding, RLVR, and non-neural search baselines. This
repo builds the converter, the verifier, and those baselines side by side so
they can be compared honestly.

## Repo layout

```
asciilm/             word -> ASCII art generator, trained from scratch
  data.py              vocabulary, column-major layout, synthetic data, split
  model.py             causal transformer with cached decoding
  train.py             python -m asciilm.train
  generate.py          python -m asciilm.generate WORD...  (demo)
  evaluate.py          python -m asciilm.evaluate  (held-out exact match)
asciiart/           deterministic image -> ASCII converter, verifier, search baseline
  render.py          render(), rasterize(), CLI entry point
  verify.py          cell-grid verifier (coverage correlation + fidelity)
  anneal.py          simulated-annealing baseline search
  cli.py             python -m asciiart.cli
  bench.py           python -m asciiart.bench
docs/
  design.md           full argument, algorithms, reward-hacking risks, eval protocol
  roadmap.md          phased plan with acceptance criteria
rlvr/                constrained decoding + GRPO/RLVR training on Sophia (P2/P3)
  constrained.py      GridConstraintLogitsProcessor (row length / charset / EOS)
  tasks.py             synthetic prompt/target-image task generator
  reward.py            TRL GRPOTrainer reward function wrapping asciiart.verify.score
  train_grpo.py         python -m rlvr.train_grpo (--eval-only or full GRPO run)
  _te_stub/            stub that shadows a broken transformer_engine import on Sophia
  eval_pair.py          paired base-vs-adapter held-out evaluation
scripts/             ALCF Sophia PBS job scripts (site-specific paths)
results/             bench.md, legacy_ocr.md, summary.md — numbers pulled from runs
legacy word-OCR pipeline (see below): ascii_generator.py, data_prep.py,
  model.py, train.py, evaluate.py, config.py
```

## Quick start: converter, verifier, search

```bash
# Render an image to ASCII (three modes: luminance, structure, edge)
python -m asciiart.cli render path/to/image.png --cols 80 --mode luminance -o output.txt

# Rasterize ASCII text back to an image and score it against the source
python -m asciiart.cli verify path/to/image.png output.txt --cols 80

# Non-neural upper baseline: simulated annealing directly on the character grid
python -m asciiart.cli anneal path/to/image.png --cols 80 --rows 24
```

The verifier's reward is `0.8 * coverage_corr + 0.2 * coverage_fidelity`,
computed on the character grid. It replaced an SSIM + edge-F1 reward that
ranked bad renders above good ones, and that is still the formula described in
`docs/design.md`; `results/summary.md` explains the change. On the 20-image
synthetic bench (`results/bench.md`), mean reward is 0.900 for annealing, 0.872
for `luminance`, 0.517 for `edge` and 0.276 for `structure`. `structure` is the
CLI default but renders filled regions and smooth gradients close to blank.

## RLVR / constrained decoding (P2/P3)

`rlvr/` runs constrained-decoding eval and GRPO training against the P1
verifier as reward, using `Qwen/Qwen2.5-0.5B-Instruct`. It was run on a GPU on
ALCF Sophia and needs extra packages (`pip install transformers trl peft
datasets`) plus access to the model on Hugging Face:

```bash
python -m rlvr.train_grpo --eval-only --model Qwen/Qwen2.5-0.5B-Instruct \
    --cols 24 --rows 12 --n-tasks 20 --device cuda

python -m rlvr.train_grpo --model Qwen/Qwen2.5-0.5B-Instruct \
    --cols 24 --rows 12 --steps 50 --num-generations 8 --n-tasks 20 --device cuda
```

Results so far: constrained decoding gives 100% valid grids versus 0%
unconstrained. **GRPO training showed no held-out improvement**: over 40 paired
held-out tasks the trained adapter won 20, lost 19 and tied 1 (mean reward
0.1177 versus 0.1180 for the base model, and 0.7969 for the luminance
converter). Earlier reported gains are void; see `results/summary.md`.

## Legacy word-OCR pipeline

The original project in this repo: generate synthetic ASCII-art renderings
of random words with `pyfiglet`, and train a small Transformer encoder to
read the word back out of the ASCII art. Kept as a self-contained pipeline;
unrelated to the image/prompt-to-ASCII problems above beyond sharing a
repo and a general interest in ASCII as a discrete grid representation.

1. **Data generation** (`ascii_generator.py`): renders random words with a
   FIGlet font and writes `data/dataset.jsonl`.
2. **Dataset prep** (`data_prep.py`): builds glyph and word-character
   vocabularies, writes an `npz` archive plus `vocabs.json`.
3. **Model** (`model.py`): Transformer encoder over the flattened ASCII-art
   token sequence, with a per-position classifier over `MAX_WORD_LEN`
   character slots.
4. **Training** (`train.py`): cross-entropy over each character position;
   reports per-position and exact-match accuracy; saves the best checkpoint.
5. **Evaluation** (`evaluate.py`): loads a checkpoint, reports accuracy on
   up to 1000 random samples of the file it is given, and prints examples. Given
   the training file, that includes training samples; the held-out figure is the
   validation accuracy `train.py` prints.

The best recorded run (30k samples, 15 epochs, one GPU) reached 0.545 exact-word
validation accuracy; see `results/legacy_ocr.md`.

### Quick start

```bash
# 1. Generate data (adjust --num-samples as desired)
python ascii_generator.py --num-samples 5000 --out-dir data

# 2. Prepare dataset
python data_prep.py --data-file data/dataset.jsonl --out npz/art_dataset.npz

# 3. Train model
python train.py --data npz/art_dataset.npz --epochs 15 --d-model 192

# 4. Evaluate
python evaluate.py --data npz/art_dataset.npz --checkpoint checkpoints/best.pt --samples 10
```

Customization: fonts via `--font` in `ascii_generator.py` (run
`pyfiglet --list_fonts` for options); word length and character set in
`config.py`; model depth/width via training arguments.

File formats: `data/dataset.jsonl` is one JSON object per line
(`{"word": ..., "art": ..., "font": ...}`); `npz/art_dataset.npz` holds `X`
and `Y` int64 arrays plus lengths; `vocabs.json` holds `input_vocab` and
`target_vocab`.

## Roadmap

Phases and acceptance criteria are in `docs/roadmap.md`. P0 (converter) is done.
P1 (verifier, annealing) and P2 (constrained decoding) work but were checked on
20 synthetic images or tasks, not the 50-image set their criteria name. P3
(GRPO) ran and showed no held-out effect. P4 (writeup) has an outline in
`docs/paper-outline.md`.

## Tests

```bash
pip install pytest
python -m pytest
```

`tests/test_asciilm.py` includes a short real training run that must reproduce
its words exactly. `tests/test_rlvr.py` is skipped without `transformers`, and
some of its tests download a tokenizer from Hugging Face.

## License

MIT
