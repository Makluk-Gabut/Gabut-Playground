# TorchLM-v2 — Bob

Bob is a small Indonesian-language model with approximately 20 million parameters, trained from scratch with PyTorch. It is the second version in TorchLM, a personal project for learning how to build language models. The model is named Bob.

This is an experimental model. Its sentences can sound fluent, but its factual accuracy is poor. It is a base language model, not a chat or instruction-following model. Read the [Limitations](#limitations) section before using it.

## At a glance

| Item | Details |
|---|---|
| Architecture | Decoder-only Transformer; 6 layers, 8 heads, 512 hidden dimensions; SwiGLU FFN (1,024); RoPE; pre-LayerNorm; tied input and output embeddings |
| Parameters | 19,965,440 |
| Vocabulary | 8,195 tokens; byte-level BPE |
| Context length | 1,024 tokens |
| Data | Indonesian; approximately 627 million training tokens and 33 million validation tokens |
| Training | 9,300 steps; batch size 42 × 1,024 tokens; approximately 400 million tokens processed |
| Training time | 2 hours 53 minutes on one NVIDIA T4 GPU |
| Final validation loss | 3.287 |
| Final validation perplexity | 26.77 |

## TorchLM series

| Version | Model | Description |
|---|---|---|
| v1 | Leo | Trained on English-language Shakespeare |
| v2 | Bob | Indonesian, approximately 20 million parameters; this project |
| v3 | Planned | A larger model (approximately 50 million parameters) trained on more and cleaner data |
| v4 | Planned | An even larger model (approximately 100 million parameters) planned to be trained with 4B tokens |

## Results

### Validation loss

Validation loss was estimated using 50 random batches.

| Step | Validation loss | Perplexity |
|---:|---:|---:|
| 1,000 | 4.0963 | 60.12 |
| 2,000 | 3.7400 | 42.10 |
| 3,000 | 3.6226 | 37.44 |
| 4,000 | 3.4966 | 33.00 |
| 5,000 | 3.5042 | 33.26 |
| 6,000 | 3.4475 | 31.42 |
| 7,000 | 3.3805 | 29.38 |
| 8,000 | 3.3491 | 28.48 |
| 9,000 | 3.3313 | 27.98 |
| 9,300 | 3.2872 | 26.77 |

Final training loss was 3.2955, close to the validation loss, with no clear sign of overfitting. The gradient norm remained between 0.45 and 0.52 during training. After 9,300 steps, the model had processed approximately 0.64 epochs of the training data.

An earlier experiment, before the fixes described below, stopped at a validation loss of approximately 3.76. It used a different configuration: batch size 80, context length 512, and 13,000 steps.

### Text quality

The model was tested with seven prompts: five in Indonesian and two in English. Each prompt was run once with greedy decoding and three times with sampling (`temperature=0.8`, `top-k=40`, `top-p=0.9`, `repetition penalty=1.1`).

“Distinct 3-gram” is the fraction of word trigrams that are unique. A score of 1.00 means no trigram repetitions; lower scores indicate more repetition. This metric does **not** measure coherence or factual accuracy.

| Decoding mode | Indonesian prompts | English prompts |
|---|---:|---:|
| Greedy | 0.13–0.23 | 0.17–0.28 |
| Sampling, average | 0.98 | 0.98 |

Greedy decoding repeatedly entered loops and repeated the same sentence. This is not unusual for a model of this size. With sampling, Indonesian output was fluent and often grammatically reasonable, but coherence usually lasted only one or two sentences before the topic shifted. English generation was poor because the training data was Indonesian; outputs sometimes switched to Indonesian mid-sentence.

Example sampled output for the prompt “Indonesia adalah negara yang”:

> Indonesia adalah negara yang kaya dengan budaya dan sejarah. Negara Indonesia menjadi salah satu negara yang menjadi sumber kekayaan dunia. Negara ini memiliki penduduk yang sangat banyak. [...]

Example greedy output for the same prompt:

> Indonesia adalah negara yang memiliki banyak sekali kekayaan alam yang sangat luar biasa. Negara ini memiliki banyak sekali kekayaan alam yang sangat luar biasa. Negara ini memiliki banyak sekali kekayaan alam yang sangat luar biasa. [...]

A factual failure from sampling:

> “...dimulai pada tahun 1968 oleh seorang pemuda bernama Tyrannus Kinetislav...”

The name and year were fabricated by the model.

The complete training log is available as `TorchLM-v2_training_log.txt`. The prompt tests can be rerun with `test_prompts.py`; decoding strategies can be compared with `compare_decoding.py`.

## Architecture and training configuration

| Setting | Value |
|---|---|
| Optimizer | AdamW; betas 0.9 and 0.95; weight decay 0.1 applied only to weight matrices |
| Learning rate | 500-step linear warmup; peak 6e-4; cosine decay to 6e-5 at step 9,300 |
| Gradient clipping | 1.0 |
| Dropout | 0.0 |
| Precision | Mixed precision (`--precision auto`) |
| Memory optimizations | Activation checkpointing and fused AdamW |
| Initialization | Normal initialization with standard deviation 0.02; residual projections scaled by `1/√(2 × number of layers)` |
| Data split | By document; 95% training and 5% validation |

## Important development fixes

The first v2 experiment produced repetitive and incoherent text. An audit identified three main causes:

1. **Incorrect RoPE layout.** Positional angles were concatenated in halves, while the rotation paired adjacent even and odd elements. This failed to preserve vector norms, with a maximum difference of 0.915. The fix uses `angles.repeat_interleave(2, dim=-1)`.
2. **Missing weight initialization.** The embedding used a standard normal distribution and was tied to the LM head. The random model’s initial loss was around 483, far above the expected value of approximately `ln(vocab)` or 9.0. After initialization was fixed, the initial loss was 9.08.
3. **Constant learning rate.** Warmup and cosine decay were added, along with learning-rate and gradient-norm logging.

Other improvements included increasing evaluation from 5 to 50 batches, setting dropout to 0, and adding top-p sampling and a repetition penalty to `generate()`.

## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

For GPU use, install PyTorch according to the instructions at <https://pytorch.org/get-started/locally/>.

### Download and clean the data

On Google Colab, mount Google Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then download and clean the dataset:

```bash
python download_hf_wikipedia.py \
  --output /content/drive/MyDrive/TorchLM-v2/data/idwiki_raw.jsonl

python clean_wikipedia.py \
  --input /content/drive/MyDrive/TorchLM-v2/data/idwiki_raw.jsonl \
  --output /content/drive/MyDrive/TorchLM-v2/data/idwiki.jsonl
```

Check the dataset card and the source snapshot’s license and attribution requirements before using or redistributing the data.

### Download a checkpoint

Checkpoint files are not included in this repository because of their size. The `bob_best.pt` checkpoint is approximately 229 MB; its download link is provided separately. After downloading, place it in the `runs/` directory.

### Test the model

Run the seven-prompt test:

```bash
python test_prompts.py \
  --run-dir runs \
  --model-file Bob.py \
  --tokenizer tokenizer.json
```

Compare decoding strategies:

```bash
python compare_decoding.py \
  --run-dir runs \
  --model-file Bob.py \
  --tokenizer tokenizer.json
```

Results are saved as `.txt` and `.json` files in `runs/`. Sampling can be adjusted with `--temperature`, `--top-k`, `--top-p`, and `--repetition-penalty`.

The test scripts add the special tokens `<|pad|>`, `<|bos|>`, and `<|eos|>` using `add_special_tokens`, bringing the tokenizer vocabulary to 8,195 tokens.

### Train Bob

The data file must be JSONL with a `text` field. A `title` field is optional.

```bash
python Bob.py \
  --data data/train.jsonl \
  --output-dir runs \
  --tokenizer tokenizer.json \
  --block-size 1024 \
  --batch-size 42 \
  --steps 9300 \
  --require-gpu
```

Token caches (`train.bin` and `validation.bin`) are created in `--output-dir` on the first run. Resume training from the latest checkpoint with:

```bash
python Bob.py \
  --data data/train.jsonl \
  --output-dir runs \
  --tokenizer tokenizer.json \
  --resume runs/bob_latest.pt
```

Run `python Bob.py --help` for all available options, including learning-rate, warmup, and resume settings.

## Repository structure

```text
TorchLM-v2/
├── Bob.py
├── Bob_monitor.py
├── README.md
├── requirements.txt
├── test_prompts.py
├── compare_decoding.py
├── tokenizer/
│   └── tokenizer.json
└── runs/
    ├── training.csv
    ├── TorchLM-v2_training_log.txt
    ├── test_prompts_bob_best_20261202_051729.json
    ├── sample.txt
    ├── loss_curve.png
    ├── config.json
    └── cache-data-marker.jsonl
```

Checkpoint files (`*.pt`) and token caches (`*.bin`) are excluded from the repository because of their size.

## Limitations

Bob is a very small experimental model. Its sentences can sound fluent, but it often fabricates facts, names, and numbers. Do not use it as an information source.

Bob is a base model: it continues text rather than answering questions or following instructions. Its English ability is very poor. Topics usually drift after one or two sentences, and greedy decoding can get stuck in repetition loops.

The model has not undergone safety filtering or alignment. Since it was trained on web or encyclopedic text, its outputs may contain bias or inappropriate content.

## Data and licenses

**Data sources:** The training corpus combines Indonesian-language data from Indonesian Wikipedia, FineWeb2 Indonesian, and CulturaX Indonesian. It is split by document into 95% training data (approximately 627 million tokens) and 5% validation data (approximately 33 million tokens).

**Code license:** The code in this repository is licensed under the [MIT License](LICENSE).

The MIT License applies to the project code. It does not automatically apply to the source datasets or model weights. Follow the license, attribution, and redistribution terms for the specific versions and subsets of Wikipedia, FineWeb2, and CulturaX used to train the model. Check those terms before distributing the datasets or checkpoint.

## Roadmap

For v3, the plan is to use a larger model, more carefully filtered data from a wider range of sources, and perplexity evaluations on the same validation set across versions. Checkpoints should also be saved at multiple training stages, rather than only at the end, to make later analysis possible.
