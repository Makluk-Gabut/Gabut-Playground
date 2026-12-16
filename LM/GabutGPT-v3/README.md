# GabutGPT-v3 (Billy)

A GPT-style language model (~50M parameters) trained specifically for **Indonesian**, built from scratch with PyTorch. "GabutGPT" is the series name, while "Billy" is the code name for this v3 model (the name is also used in the code and checkpoint filenames).

## Summary

| Item | Value |
| :---- | :---- |
| Parameters | ~50.1M (16384 x 640 embeddings included, weight tying) |
| Vocabulary | 16,384 (byte-level BPE, including special tokens) |
| Context | 1024 tokens |
| Training data | ~1.0 billion tokens (1,000,414,403) |
| Validation data | 5,080,083 tokens (~0.5% of documents, split by document) |
| Tokens per iteration | 8 x 8 x 1024 = 65,536 |
| Training target | 15,259 iterations (old README) / `--max_iters 15300` (used in the notebook), ~1 epoch |
| Speed | Average ~22 thousand tokens/second in the logs (about 12 hours for 1 billion tokens) |

## Architecture

- Decoder-only Transformer, 8 layers, `n_embd=640`, 10 heads (`head_dim=64`), 1024-token context
- RoPE, SwiGLU (`ffn_hidden=1728`), RMSNorm, QK-Norm, weight tying
- Attention through `scaled_dot_product_attention` (Flash / memory-efficient mode selected automatically by PyTorch)
- Byte-level BPE tokenizer, 16384 vocabulary (including special tokens)
- Mixed precision: bf16 on Ampere and newer GPUs, fp16 + GradScaler on other GPUs (for example, T4)

## Folder contents

| File | Purpose |
| :---- | :---- |
| `Billy.py` | Model, training, and text generation |
| `generate_billy.py` | Standalone generation script: only requires a checkpoint and tokenizer, without training data |
| `train_tokenizer.py` | Trains a 16k BPE tokenizer |
| `prepare_data.py` | Tokenizes data into `train.bin` / `val.bin` |
| `data_sources.py` | Shared data reader (HuggingFace and local files), text cleaning, and train/validation splitting |
| `spam_check.py` | Measures the percentage of online gambling spam in `train.bin` (read-only) |
| `tokenizer.json` | Tokenizer produced by `train_tokenizer.py` |
| `logs/` | `train_log.csv` and `samples.txt` |

## Installation

```sh
pip install torch tokenizers datasets
```

`datasets` is only required when data is loaded from HuggingFace.

## Data sources

Three sources are combined in round-robin fashion (equal document proportions per source):

- `hf:uonlp/CulturaX:id`
- `hf:HuggingFaceFW/fineweb-2:ind_Latn`
- `hf:wikimedia/wikipedia:20231101.id`

In addition to `hf:...`, `--sources` also accepts local paths: directories, `.txt` files, `.jsonl` files, or `.jsonl.gz` files (each JSON line must contain a `text` field).

Automatic cleaning: Unicode NFC normalization, empty-line cleanup, discarding documents under 200 characters (`--min_chars`) or containing less than 70% letters/spaces.

## Usage steps

### 1. Train the tokenizer

```sh
python train_tokenizer.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn hf:wikimedia/wikipedia:20231101.id \
  --vocab_size 16384 --max_chars 300000000 --out tokenizer.json
```

CulturaX is gated: run `hf auth login` (or `huggingface-cli login` on older versions) and accept the dataset terms on the dataset page.

Tokenizer v3 results (tested on 333 held-out documents): 4.63 characters/token, 4.65 bytes/token, 1.55 tokens/word, and 0/200 documents failed round-trip validation. Special tokens: `<|pad|>`=0, `<|eos|>`=1, `<|user|>`=2, `<|assistant|>`=3, `<|system|>`=4, `<|reserved0..2|>`=5-7. Tokenizer training took about 3.4 minutes.

### 2. Prepare the data

> **Warning:** `prepare_data.py` opens `train.bin` and `val.bin` in write mode, so running it again with the same `--out_dir` **overwrites the old data** (the files are cleared immediately, even before downloading the new data finishes). If `data/` already contains good data, do not rerun it without first making a copy or using a different `--out_dir`. In Google Drive, older versions can be restored through Manage versions (for approximately 30 days unless set to Keep forever).

```sh
python prepare_data.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn hf:wikimedia/wikipedia:20231101.id \
  --tokenizer tokenizer.json --out_dir data --max_tokens 1000000000
```

Result:

- `data/train.bin` and `data/val.bin` (`uint16`), with each document ending in the `<|eos|>` token
- `data/meta.json` (token count, vocabulary size, `val_tokens_per_byte` = 0.2169 for calculating bits per byte)

The train/validation split is performed per document (by hash), so the validation set does not leak into the training set.

Other options: `--val_permille` (default 5), `--max_docs_per_source`, `--min_chars` (default 200), `--dedup` (remove exact duplicates, using RAM), `--batch_docs`.

### 3. Training

```sh
python Billy.py --data_dir data --tokenizer tokenizer.json --max_iters 15300 --no_compile
```

Training automatically resumes from `billy_latest.pt` if it exists. Press Ctrl+C at any time; the latest checkpoint will be saved.

Data is shuffled without replacement within one epoch and is determined purely by the iteration number, so resuming continues exactly from the last position.

Options:

| Option | Description |
| :---- | :---- |
| `--data_dir` | Data directory (default `data`) |
| `--tokenizer` | Tokenizer path (default `tokenizer.json`) |
| `--max_iters` | Change the number of iterations |
| `--no_compile` | Disable `torch.compile` |
| `--generate_only` | Generate text only from a checkpoint (see step 4) |

### 4. Text generation

Without training data (only `tokenizer.json` and a checkpoint are required):

```sh
python generate_billy.py --prompt "Indonesia adalah"
python generate_billy.py --interactive --temperature 0.7
python generate_billy.py --ckpt billy_latest.pt --max_new_tokens 300
```

Or through `Billy.py`:

```sh
python Billy.py --generate_only --prompt "Indonesia adalah" --temperature 0.8 --max_new_tokens 200
```

Uses `billy_best.pt` (lowest validation loss); if unavailable, uses `billy_latest.pt`. Default sampling: temperature 0.8, top-k 50, top-p 0.9, repetition penalty 1.1, no-repeat 4-gram, KV cache.

### 5. Check gambling spam in the data

```sh
python spam_check.py --data data/train.bin --tokenizer tokenizer.json
```

This is useful because Indonesian web data contains a lot of online gambling spam (see the note below).

## Training output

| File | Contents |
| :---- | :---- |
| `billy_best.pt` | Checkpoint with the lowest validation loss (~600 MB) |
| `billy_latest.pt` | Latest checkpoint (used for resume, ~600 MB) |
| `logs/train_log.csv` | step, loss, validation loss, BPB, LR, gradient norm, tokens/second |
| `logs/samples.txt` | Automatic generation examples for each evaluation (3 prompts) |

## Training results

From `logs/train_log.csv` (evaluation every 250 iterations, 40 batches). Loss is calculated per token; use BPB when comparing models because loss depends on vocabulary size.

| Step | Val loss | Val BPB |
| :---- | :---- | :---- |
| 0 | 9.823 | 3.074 |
| 250 | 5.784 | 1.810 |
| 1000 | 4.006 | 1.254 |
| 2000 | 3.733 | 1.168 |
| 4750 | 3.464 | 1.084 |
| 12000 | 3.173 | 0.993 |
| 13250 | 3.158 | 0.988 |
| 14500 | 3.149 | 0.986 |

- The best (`billy_best.pt`) and latest (`billy_latest.pt`) checkpoints are both at **step 14,500**: validation loss **3.149** (perplexity ~23.3), **0.986 BPB**. The 14,500 value comes from the checkpoint contents, not the CSV.
- The saved CSV log is incomplete: it only covers steps 0 through 4,760 and 11,520 through 13,320. The latest checkpoint was saved at step 14,500, before reaching the 15,259/15,300-iteration target.
- 400-iteration warmup, peak learning rate 5e-4 with cosine decay to 10%. Gradient norm dropped from ~4.8 at the beginning to ~0.39 at the end.

## Configuration

All settings are in `BillyConfig` in `Billy.py`. The settings commonly changed are:

| Parameter | Default | Notes |
| :---- | :---- | :---- |
| `batch_size` | 8 | Reduce if OOM occurs, for example 4 |
| `grad_accum_steps` | 8 | Increase when `batch_size` is reduced to keep the effective batch size, for example 16 |
| `max_iters` | 15259 | 8 x 8 x 1024 = 65,536 tokens per iteration, so 15259 iterations = ~1 billion tokens (although not exactly) |
| `learning_rate` | 5e-4 | Cosine decay to 10%, 400-iteration warmup |
| `dropout` | 0.0 | Increase (for example, 0.1) only if the dataset is small |
| `qk_norm` | True | Stabilizes attention |
| `eval_interval` | 250 | Evaluation + automatic samples |
| `save_interval` | 500 | Save `billy_latest.pt` |

## Troubleshooting

- **OOM:** Set `batch_size` to 4 and `grad_accum_steps` to 16.
- **Error during compilation or the first iteration is very slow:** Run with `--no_compile`. Compilation can take time during the initial iterations.
- **`cannot mmap an empty file`:** `train.bin` or `val.bin` is 0 bytes (data was lost or overwritten). Run `prepare_data.py` again or restore it from Google Drive version history.
- **`vocab data != tokenizer`:** The data was created with a different tokenizer. Run `prepare_data.py` again.
- **High gradient norm (`[WARN]` warning):** Reduce `learning_rate` or inspect data quality.
- **Comparing models:** Use BPB instead of loss because loss depends on vocabulary size.

## Notes

- The model is small (50M parameters) and only trained for ~1 epoch, so the text flows but frequently invents facts (hallucinations). For example, "Jakarta merupakan..." may continue to a different city.
- Raw web data contains online gambling spam. At step 12,000, the prompt "Indonesia adalah" generated lottery gambling site text. Use `spam_check.py` and consider filtering the data before the next training run.
- A future version may have a stricter filter.

Gosh bro, v3 has way too many problems.