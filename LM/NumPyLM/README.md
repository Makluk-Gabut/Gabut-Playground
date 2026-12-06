# TorchLM — Shakespeare language-model experiment

TorchLM is a small, decoder-only Transformer language model, implemented twice: once in **PyTorch** and once in **pure NumPy** (the NumPy edition, with a hand-written forward and backward pass). This project is a proof of concept: it demonstrates that a compact model can learn surface-level patterns from a Shakespeare text corpus, including Early Modern English spellings, speaker labels, and play-like dialogue formatting. It is not intended to produce reliable or consistently coherent prose.

## Project contents

- `Leo.py` — PyTorch implementation: tokenizer preparation, model definition, training, checkpoint saving, and text generation.
- `Leo_numpy.py` — NumPy edition: the same model configuration, trained on CPU with manual backpropagation.
- `test_leo_numpy.py` — correctness tests for the NumPy edition (gradient check and RoPE check).
- `nanolm_bpe_2k.json` — the trained byte-level BPE tokenizer used for the experiment.
- `loss.csv` and `loss.png` — recorded training and validation loss.
- `training_12000.log` — training log for the 12,000-step run.
- `torchlm_inference_tuning.csv` — sample outputs from decoding-parameter experiments.

The training corpus and model checkpoint are not included. Supply the corpus yourself and keep it consistent with the tokenizer/checkpoint when reproducing inference.

## Requirements

- Python 3.10 or later
- PyTorch 2.3 or later (PyTorch edition only)
- NumPy (NumPy edition)
- `tokenizers` (see `requirements.txt`)
- CUDA GPU is recommended for training the PyTorch edition; CPU is supported but can be much slower. The NumPy edition always runs on CPU.

## Installation

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

# Part 1 — PyTorch edition

## Prepare a tokenizer

If you have the text corpus and want to train a tokenizer:

```bash
python torchlm.py \
  --data /path/to/shakespeare_corpus.txt \
  --prepare-tokenizer \
  --tokenizer nanolm_bpe_2k.json \
  --vocab-size 2000
```

The repository already includes `nanolm_bpe_2k.json` from the experiment, so you can reuse it when the corpus/checkpoint pairing is appropriate.

## Train

```bash
python torchlm.py \
  --data /path/to/shakespeare_corpus.txt \
  --tokenizer nanolm_bpe_2k.json \
  --steps 12000 \
  --batch-size 32 \
  --block-size 128 \
  --eval-interval 250 \
  --checkpoint nanolm_2k_12000.pt \
  --best-checkpoint nanolm_2k_12000_best.pt
```

The script splits the token stream into training and validation portions, evaluates periodically, and saves the best-validation and final checkpoints. On a CUDA GPU, automatic precision selection uses BF16 when supported, otherwise FP16. You can select `--device` and `--precision` explicitly; run `python torchlm.py --help` to see all options.

## Generate text

Training prints a generated sample at the end. You can change the prompt and decoding settings with the command-line options, for example:

```bash
python torchlm.py \
  --data /path/to/shakespeare_corpus.txt \
  --tokenizer nanolm_bpe_2k.json \
  --resume nanolm_2k_12000_best.pt \
  --steps 12000 \
  --prompt "To be, or not to be:" \
  --generate 120
```

Note: in the current script, `--resume` resumes training rather than providing a standalone inference-only command. The Python API also exposes `NanoTransformer.generate(...)` for sampling from a loaded model. Sampling temperature and `top_k` control token selection and variation; they cannot make the model learn patterns it did not learn during training.

---

# Part 2 — NumPy edition

`Leo_numpy.py` trains the same small decoder from scratch using only NumPy for the model, backpropagation, and optimizer (the `tokenizers` library is used only for the BPE tokenizer). It has the same configuration and parameter count as the PyTorch edition (2,238,976), which makes it useful for studying how a Transformer's backward pass works and for cross-checking the PyTorch model.

## Model

| Item | Value |
|---|---|
| Architecture | Decoder-only, pre-LayerNorm, 10 layers, 4 heads |
| Width | `embed_dim=128`, feed-forward `512` (GELU) |
| Position encoding | RoPE (rotation of adjacent pairs) |
| Embeddings | Input and output embeddings are tied |
| Regularization | Dropout 0.1 (training only), AdamW weight decay 0.1 on matrices (including the embedding) |
| Optimizer | AdamW (β1 0.9, β2 0.999), global gradient-norm clipping at 1.0 |
| Context | `max_len` equals `--block-size` (default 128) |
| Precision | float32 weights and activations; the loss is computed in float64 |

## Prepare a tokenizer

`--prepare-tokenizer` trains the tokenizer, saves it, and exits:

```bash
python Leo_numpy.py \
  --data /path/to/shakespeare_corpus.txt \
  --prepare-tokenizer \
  --tokenizer nanolm_bpe_2k.json \
  --vocab-size 2000
```

The tokenizer is shared with the PyTorch edition, so you can reuse `nanolm_bpe_2k.json` directly.

## Train

```bash
python Leo_numpy.py \
  --data /path/to/shakespeare_corpus.txt \
  --tokenizer nanolm_bpe_2k.json \
  --steps 12000 \
  --batch-size 8 \
  --block-size 128 \
  --eval-interval 250 \
  --eval-batches 40 \
  --output-dir runs
```

Defaults: `--batch-size 8`, `--eval-batches 5`, `--learning-rate 3e-4`, `--weight-decay 0.1`, `--seed 1337`. The corpus is split 90% / 10% into training and validation portions (by position).

Output files in `--output-dir`:

| File | Content |
|---|---|
| `leo_numpy_training.csv` | `step, train_loss, val_loss, val_perplexity, grad_norm, elapsed_seconds` at every evaluation |
| `leo_numpy_best.npz` | Weights and optimizer state at the best validation loss |
| `leo_numpy_latest.npz` | Latest weights and optimizer state (saved every 500 steps and at the end) |

To resume training, pass the latest checkpoint; `--steps` is the **total** number of steps:

```bash
python Leo_numpy.py --data /path/to/shakespeare_corpus.txt --tokenizer nanolm_bpe_2k.json \
  --steps 12000 --block-size 128 --resume runs/leo_numpy_latest.npz
```

Notes on the logged losses:

- `train_loss` and `val_loss` are both measured in evaluation mode (no dropout) on randomly drawn windows. With the default `--eval-batches 5` the estimate covers only ~5 thousand tokens and is noisy, so the curves can jump by several tenths from one evaluation to the next. Use `--eval-batches 40` or more for stable curves.
- The "best" checkpoint is chosen by this validation estimate, so a noisy estimate can select a lucky step rather than the truly best one.
- `grad_norm` is the norm *before* clipping.

## Generate text

The script has no generation command line. Use the Python API:

```python
from tokenizers import Tokenizer
from Leo_numpy import AdamW, DEFAULT_CONFIG, LeoNumpy

tok = Tokenizer.from_file("nanolm_bpe_2k.json")
config = dict(DEFAULT_CONFIG, max_len=128)          # must match the --block-size used for training
model = LeoNumpy(tok.get_vocab_size(), config)
model.load("runs/leo_numpy_best.npz", AdamW(model.params, 3e-4, 0.1))

print(model.generate(tok, "To be, or not to be:", max_new_tokens=120,
                     temperature=0.8, top_k=40, seed=1))
```

NumPy checkpoints (`.npz`) and PyTorch checkpoints (`.pt`) are not interchangeable.

## Tests

Hand-written backpropagation fails silently: shapes match, nothing crashes, and the loss can still go down while the gradients are wrong. Run the tests before any long training run and after any change to the model:

```bash
python test_leo_numpy.py
```

- **Gradient check:** compares the analytic gradient of every parameter type against a finite-difference estimate (float64, tiny model).
- **RoPE check:** the attention score between two positions must depend only on their distance, not on their absolute positions.

RoPE note: this implementation rotates *adjacent* pairs `(x0, x1), (x2, x3), …`, so the angle table must repeat each angle for both elements of a pair (`np.repeat(angles, 2, axis=-1)`). Mixing it with the "split-half" layout (`np.concatenate((angles, angles))`, which belongs to a rotation of `(x_i, x_{i+d/2})`) produces a transform that is not a rotation and makes the backward pass incorrect. Keep the angle table and the rotation function in the same convention.

---

## Experiment snapshot

The included log records a 12,000-step run of the PyTorch edition with a 2,000-token vocabulary and 2,238,976 trainable parameters. Its best recorded validation loss was approximately **3.4607** at step **11,250**. Generated samples imitate some Shakespeare-like formatting and spelling, but sentence-level coherence is limited. This is an expected limitation of this small proof-of-concept model, not a claim that it understands Shakespeare.

No NumPy-edition results are recorded yet.

The loss curve and sample-tuning CSV are included as experiment artifacts. Results depend on the exact corpus, tokenizer, checkpoint, and sampling settings.

## Limitations

- A generated passage can mix characters, plays, and unrelated dialogue.
- The model predicts tokens from training patterns; it does not verify facts or preserve plot/context reliably.
- Sampling settings affect diversity and repetition, not the underlying learned capability.
- The NumPy edition is CPU-only and much slower than the PyTorch edition; it is meant for learning and verification, not for speed.
- Use only corpora you are permitted to train on, and review their license/terms before redistribution.
