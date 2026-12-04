# TorchLM-v1 — Leo NumPy Edition

A NumPy-only, from-scratch training implementation based on the Leo model in `LM/TorchLM/Leo.py`. It manually implements the decoder Transformer forward pass, backpropagation, AdamW updates, RoPE, and sampling. The `tokenizers` package handles the existing byte-level BPE tokenizer format.

This edition does **not** load or convert PyTorch `.pt` checkpoints. It initializes a new model and writes its own `.npz` checkpoints. The NumPy model is intended to reproduce Leo's architecture and existing RoPE angle layout, not to match the original PyTorch weights or training numerics exactly.

## Model configuration

Defaults follow Leo's current script: 128 hidden dimensions, 4 attention heads, 10 Transformer layers, FFN width 512, context length 128, GELU, tied input/output embeddings, and byte-level BPE. The tokenizer vocabulary is read from the tokenizer JSON; it is not assumed to be exactly 2,000 entries.

## Colab training

1. Create a Colab notebook and select a runtime. This implementation uses NumPy on CPU; a GPU runtime does not make these NumPy operations run on the GPU.
2. Mount Google Drive so training outputs survive runtime resets:

```python
from google.colab import drive
drive.mount('/content/drive')
```

3. Clone the repository and enter this directory:

```bash
!git clone https://github.com/Makluk-Gabut/Gabut-Playground.git /content/Gabut-Playground
%cd /content/Gabut-Playground/LM/TorchLM/NumPyLM
!python -m pip install -r requirements.txt
```

4. Download the complete Shakespeare collection from Project Gutenberg, prepare a tokenizer if needed, and start fresh training. Outputs are written to Drive:

```bash
!python colab_train.py \
  --output-dir /content/drive/MyDrive/TorchLM-v1-NumPy/runs \
  --steps 12000 \
  --batch-size 8 \
  --block-size 128
```

`colab_train.py` downloads Gutenberg ebook 100 (`pg100.txt`) if no corpus file exists in the output directory. It trims the standard Gutenberg header/footer when found. It creates a new 2,000-token byte-level BPE tokenizer in the output directory when one is not supplied. To reuse Leo's checked-in tokenizer, pass its path explicitly, for example:

```bash
!python colab_train.py \
  --output-dir /content/drive/MyDrive/TorchLM-v1-NumPy/runs \
  --tokenizer /content/Gabut-Playground/LM/TorchLM/nanolm_bpe_2k.json \
  --steps 12000
```

The Gutenberg text is a public-domain edition in the United States; check the Project Gutenberg terms and the laws applicable where you use or redistribute it.

## Training directly

From this directory, with a UTF-8 corpus and tokenizer:

```bash
python -m pip install -r requirements.txt
python Leo_numpy.py \
  --data /path/to/shakespeare.txt \
  --tokenizer /path/to/nanolm_bpe_2k.json \
  --steps 12000 \
  --batch-size 8 \
  --block-size 128 \
  --checkpoint runs/leo_numpy_latest.npz \
  --best-checkpoint runs/leo_numpy_best.npz
```

To prepare a new tokenizer from a corpus first:

```bash
python Leo_numpy.py \
  --data /path/to/shakespeare.txt \
  --tokenizer runs/nanolm_bpe_2k.json \
  --vocab-size 2000 \
  --prepare-tokenizer
```

Resume only when explicitly requested, using a NumPy checkpoint made by this implementation:

```bash
python Leo_numpy.py \
  --data /path/to/shakespeare.txt \
  --tokenizer runs/nanolm_bpe_2k.json \
  --resume runs/leo_numpy_latest.npz \
  --checkpoint runs/leo_numpy_latest.npz \
  --best-checkpoint runs/leo_numpy_best.npz
```

The corpus and tokenizer must match the checkpoint. Resume restores model weights and AdamW state. Checkpoints are saved atomically as `.npz`; training metrics are recorded in CSV.

## Files

```text
NumPyLM/
├── Leo_numpy.py       NumPy model, manual gradients, optimizer, training and generation
├── colab_train.py     Shakespeare download/cleanup and Colab training launcher
├── requirements.txt   NumPy and tokenizer dependencies
└── README.md          Setup, Colab, training, and resume instructions
```

## Performance and limitations

This is an educational NumPy port, not a fast training backend. Training a 10-layer model for 12,000 steps may take a long time, including on Colab. Start with a short smoke test such as `--steps 2 --batch-size 1 --eval-interval 1 --eval-batches 1`; increase settings only after it completes successfully. Reduce batch size or context length if memory is insufficient.

PyTorch's optimizer kernels, accelerator support, exact initialization, and floating-point operation ordering are not reproduced. The NumPy run will therefore not be numerically identical to Leo's PyTorch experiment. The script deliberately mirrors the existing RoPE angle layout. Do not treat generated text as reliable factual content.
