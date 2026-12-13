# GabutGPT-Special — Leo, a Transformer language model in pure NumPy

GabutGPT-Special is a small, decoder-only Transformer language model whose model, backpropagation, and optimizer are all written by hand in NumPy (the `tokenizers` library is used only for the BPE tokenizer). It is a proof of concept and a learning project: it shows that a compact model can learn surface-level patterns from a text corpus (in the experiments here, Shakespeare), including spelling, speaker labels, and dialogue formatting. It is not intended to produce reliable or consistently coherent prose.

## Project contents

- `Leo_numpy.py` — tokenizer preparation, model with manual forward/backward passes, AdamW, training, checkpointing, and text generation.
- `test_leo_numpy.py` — correctness tests (gradient check and RoPE check).
- A tokenizer file written by `--prepare-tokenizer` (default name `nanolm_bpe_2k.json`).
- `runs/` — created during training: CSV log and checkpoints (see below).

The training corpus is not included. Supply your own, and keep it consistent with the tokenizer and checkpoints.

## Requirements

- Python 3.10 or later
- `numpy`
- `tokenizers`

Everything runs on CPU; no GPU is used.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install numpy tokenizers
```

## Model

| Item | Value |
|---|---|
| Architecture | Decoder-only, pre-LayerNorm, 10 layers, 4 heads |
| Width | `embed_dim=128`, feed-forward `512` (GELU) |
| Parameters | 2,238,976 (with a 2,000-token vocabulary) |
| Position encoding | RoPE (rotation of adjacent pairs) |
| Embeddings | Input and output embeddings are tied |
| Regularization | Dropout 0.1 (training only), AdamW weight decay 0.1 on matrices (including the embedding) |
| Optimizer | AdamW (β1 0.9, β2 0.999), global gradient-norm clipping at 1.0 |
| Context | `max_len` equals `--block-size` (default 128) |
| Precision | float32 weights and activations; the loss is computed in float64 |

## Prepare a tokenizer

`--prepare-tokenizer` trains a byte-level BPE tokenizer, saves it, and exits:

```bash
python Leo_numpy.py \
  --data /path/to/corpus.txt \
  --prepare-tokenizer \
  --tokenizer nanolm_bpe_2k.json \
  --vocab-size 2000
```

## Train

```bash
python Leo_numpy.py \
  --data /path/to/corpus.txt \
  --tokenizer nanolm_bpe_2k.json \
  --steps 12000 \
  --batch-size 8 \
  --block-size 128 \
  --eval-interval 250 \
  --eval-batches 40 \
  --output-dir runs
```

Defaults: `--batch-size 8`, `--eval-batches 5`, `--learning-rate 3e-4`, `--weight-decay 0.1`, `--seed 1337`. The token stream is split 90% / 10% into training and validation portions (by position).

Output files in `--output-dir`:

| File | Content |
|---|---|
| `leo_numpy_training.csv` | `step, train_loss, val_loss, val_perplexity, grad_norm, elapsed_seconds` at every evaluation |
| `leo_numpy_best.npz` | Weights and optimizer state at the best validation loss |
| `leo_numpy_latest.npz` | Latest weights and optimizer state (saved every 500 steps and at the end) |

To resume training, pass the latest checkpoint. `--steps` is the **total** number of steps:

```bash
python Leo_numpy.py --data /path/to/corpus.txt --tokenizer nanolm_bpe_2k.json \
  --steps 12000 --block-size 128 --resume runs/leo_numpy_latest.npz
```

Notes on the logged losses:

- `train_loss` and `val_loss` are both measured in evaluation mode (no dropout) on randomly drawn windows. With the default `--eval-batches 5` the estimate covers only about 5 thousand tokens and is noisy, so the curves can jump by several tenths between evaluations. Use `--eval-batches 40` or more for stable curves.
- The "best" checkpoint is chosen by this validation estimate, so a noisy estimate can select a lucky step rather than the truly best one.
- `grad_norm` is the norm *before* clipping.
- Overfitting shows as training loss that keeps falling while validation loss rises and stays up, not as a single noisy jump.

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

Sampling temperature and `top_k` control token selection and variation; they cannot make the model learn patterns it did not learn during training.

## Tests

Hand-written backpropagation fails silently: shapes match, nothing crashes, and the loss can still go down while the gradients are wrong. Run the tests before any long training run and after any change to the model:

```bash
python test_leo_numpy.py
```

- **Gradient check:** compares the analytic gradient of every parameter type against a finite-difference estimate (float64, tiny model).
- **RoPE check:** the attention score between two positions must depend only on their distance, not on their absolute positions.

RoPE note: this implementation rotates *adjacent* pairs `(x0, x1), (x2, x3), …`, so the angle table must repeat each angle for both elements of a pair (`np.repeat(angles, 2, axis=-1)`). Mixing it with the "split-half" layout (`np.concatenate((angles, angles))`, which belongs to a rotation of `(x_i, x_{i+d/2})`) produces a transform that is not a rotation and makes the backward pass incorrect. Keep the angle table and the rotation function in the same convention.

## Results

No training results are recorded yet.

## Limitations

- A generated passage can mix characters, plays, and unrelated dialogue.
- The model predicts tokens from training patterns; it does not verify facts or preserve plot/context reliably.
- Sampling settings affect diversity and repetition, not the underlying learned capability.
- It is CPU-only and slow; it is meant for learning and verification, not for speed.
- Use only corpora you are permitted to train on, and review their license/terms before redistribution.
