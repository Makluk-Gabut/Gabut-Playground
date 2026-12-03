"""TorchLM-v2 model Bob (fixed v2): Bob_fixed.py + patch resume/scheduler/sampling/CSV.

Perubahan dari Bob_monitor.py (sudah ada di Bob_fixed.py):
  1. RoPE: angles di-repeat_interleave(2) agar cocok dengan rotasi pasangan (even, odd).
  2. Inisialisasi bobot: normal std 0.02 (+ skala residual), loss awal harus ~ln(vocab) ~ 9.01.
  3. LR schedule: linear warmup + cosine decay ke min_lr (fungsi murni dari step).
  4. AdamW: betas (0.9, 0.95), weight decay hanya untuk matriks bobot.
  5. Logging lr + grad_norm di CSV dan CLI; eval_batches default 50.
  6. dropout default 0.0.
  7. generate(): top-p dan repetition penalty.

Patch tambahan di versi ini:
  A. Checkpoint menyimpan state GradScaler dan RNG (Python, NumPy, PyTorch CPU/CUDA);
     resume memulihkannya. Checkpoint lama tanpa RNG: seed = seed + start_step.
  B. Resume memakai konfigurasi LR schedule dari checkpoint (max_lr, min_lr, warmup, total steps).
     CLI hanya dipakai bila diberi --override-schedule (mis. untuk memperpanjang --steps).
  C. Validasi argumen sampling (top_k >= 0, 0 < top_p <= 1, repetition_penalty > 0,
     temperature > 0). Dicek di awal main() sehingga error tidak muncul setelah training berjam-jam.
  D. training.csv tidak lagi tercampur antar eksperimen: run baru (tanpa --resume) memindahkan
     log lama ke training_<timestamp>.csv; resume dengan header CSV berbeda juga dicadangkan.
     Run baru di output dir yang sudah punya checkpoint ditolak kecuali --overwrite.

Training harus dari NOL (checkpoint lama dilatih dengan RoPE yang salah).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError as exc:
    raise SystemExit("Install dependencies with: pip install -r requirements.txt") from exc

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
MAX_VOCAB_SIZE = 8195
MAX_PARAMETERS = 20_000_000
CSV_HEADER = ["step", "train_loss", "validation_loss", "perplexity", "seconds", "lr", "grad_norm"]


@dataclass
class Config:
    vocab_size: int
    embed_dim: int = 512
    nhead: int = 8
    num_layers: int = 6
    ff_dim: int = 1024
    max_len: int = 512
    dropout: float = 0.0
    activation: str = "swiglu"


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2:
            raise ValueError("RoPE head dimension must be even")
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        dim = q.size(-1)
        angles = positions.to(device=q.device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        # FIX: rotate() memakai pasangan (even, odd) yang bersebelahan, jadi sudut harus
        # di-interleave [t0, t0, t1, t1, ...] -- bukan di-concat [t0..tn, t0..tn].
        angles = angles.repeat_interleave(2, dim=-1)[None, None, :, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotate(x):
            paired = x.reshape(*x.shape[:-1], dim // 2, 2)
            even, odd = paired.unbind(-1)
            return torch.stack((-odd, even), dim=-1).flatten(-2)

        return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, nhead: int, dropout: float):
        super().__init__()
        if embed_dim % nhead:
            raise ValueError("embed_dim must be divisible by nhead")
        self.nhead, self.head_dim = nhead, embed_dim // nhead
        if self.head_dim % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rope = RotaryEmbedding(self.head_dim)
        self.dropout = dropout

    def forward(self, x, positions):
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(q, k, positions)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, hidden_dim)
        self.up_proj = nn.Linear(embed_dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config.embed_dim, config.nhead, config.dropout)
        self.ln2 = nn.LayerNorm(config.embed_dim)
        if config.activation == "swiglu":
            self.mlp = SwiGLU(config.embed_dim, config.ff_dim, config.dropout)
        elif config.activation == "gelu":
            self.mlp = nn.Sequential(
                nn.Linear(config.embed_dim, config.ff_dim), nn.GELU(),
                nn.Linear(config.ff_dim, config.embed_dim), nn.Dropout(config.dropout),
            )
        else:
            raise ValueError("activation must be 'gelu' or 'swiglu'")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, positions):
        x = x + self.dropout(self.attn(self.ln1(x), positions))
        return x + self.mlp(self.ln2(x))


def validate_sampling(temperature, top_k, top_p, repetition_penalty, max_new_tokens):
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0 (got {temperature})")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0 (got {max_new_tokens})")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0; 0 menonaktifkan top-k (got {top_k})")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1]; 1.0 menonaktifkan top-p (got {top_p})")
    if repetition_penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0; 1.0 menonaktifkan (got {repetition_penalty})")


class Bob(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying
        self.apply(self._init_weights)
        # Skala proyeksi residual (gaya GPT-2) agar varians tidak membesar seiring kedalaman.
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("down_proj.weight") \
                    or (name.endswith("mlp.2.weight") and config.activation == "gelu"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, token_ids):
        _, seq_len = token_ids.shape
        if seq_len > self.config.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.config.max_len}")
        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.token_embedding(token_ids)
        for block in self.blocks:
            # Always recompute block activations during backward to reduce training memory.
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, positions, use_reentrant=False)
            else:
                x = block(x, positions)
        return self.lm_head(self.final_norm(x))

    @torch.inference_mode()
    def generate(self, tokenizer, prompt, bos_id, eos_id, max_new_tokens=200,
                 temperature=0.8, top_k=40, top_p=1.0, repetition_penalty=1.0):
        validate_sampling(temperature, top_k, top_p, repetition_penalty, max_new_tokens)
        device = next(self.parameters()).device
        ids = ([bos_id] + tokenizer.encode(prompt, add_special_tokens=False).ids)[-self.config.max_len:]
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                context = torch.tensor([ids[-self.config.max_len:]], dtype=torch.long, device=device)
                logits = self(context)[0, -1].float()
                if repetition_penalty != 1.0:
                    seen = torch.tensor(sorted(set(ids[-256:])), dtype=torch.long, device=device)
                    vals = logits[seen]
                    logits[seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                logits = logits / temperature
                if top_k > 0:
                    k = min(top_k, logits.numel())
                    logits = logits.masked_fill(logits < torch.topk(logits, k).values[-1], float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    remove = (probs.cumsum(-1) - probs) > top_p  # token pertama selalu dipertahankan
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)
                next_id = int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
                if next_id == eos_id:
                    break
                ids.append(next_id)
        finally:
            self.train(was_training)
        return tokenizer.decode(ids, skip_special_tokens=True)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_lr(step, max_lr, min_lr, warmup_steps, total_steps):
    """Linear warmup lalu cosine decay. Murni fungsi dari step -> resume otomatis benar."""
    if step <= warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model, lr, weight_decay, use_fused):
    decay, no_decay = [], []
    for name, param in model.named_parameters():  # parameter yang di-tie hanya muncul sekali
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "token_embedding" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)


def capture_rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())  # harus tensor CPU, walau checkpoint di-load ke GPU
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        except Exception as exc:  # jumlah GPU berbeda, dll.
            print(f"WARNING: CUDA RNG state tidak bisa dipulihkan ({exc})")


def prepare_log(log_path: Path, resume: bool) -> bool:
    """Return True bila header CSV perlu ditulis. Log lama yang tidak kompatibel dicadangkan."""
    if log_path.exists() and log_path.stat().st_size > 0:
        with log_path.open("r", encoding="utf-8") as file:
            existing_header = file.readline().strip().split(",")
        if resume and existing_header == CSV_HEADER:
            return False
        backup = log_path.with_name(f"{log_path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{log_path.suffix}")
        log_path.rename(backup)
        reason = "run baru" if not resume else "header CSV berbeda"
        print(f"Log lama dicadangkan ({reason}): {backup}")
    return True


def iter_documents(path: Path) -> Iterator[str]:
    if path.suffix.lower() != ".jsonl":
        text = path.read_text(encoding="utf-8")
        if text.strip():
            yield text
        return
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            body = str(item.get("text", "")).strip()
            title = str(item.get("title", "")).strip()
            if body:
                yield f"{title}\n{body}" if title else body


def train_tokenizer(data_path: Path, tokenizer_path: Path, vocab_size: int):
    if not 300 <= vocab_size <= MAX_VOCAB_SIZE:
        raise ValueError(f"vocab-size must be between 300 and {MAX_VOCAB_SIZE}")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.ByteLevel()])
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", PAD_TOKEN, BOS_TOKEN, EOS_TOKEN],
    )
    tokenizer.train_from_iterator(iter_documents(data_path), trainer=trainer)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))
    return tokenizer


def prepare_token_files(data_path: Path, tokenizer: Tokenizer, output_dir: Path):
    train_path, val_path = output_dir / "train.bin", output_dir / "validation.bin"
    if train_path.exists() and val_path.exists():
        return train_path, val_path
    bos_id, eos_id = tokenizer.token_to_id(BOS_TOKEN), tokenizer.token_to_id(EOS_TOKEN)
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer is missing BOS/EOS tokens")
    train_count = val_count = 0
    with train_path.open("wb") as train_file, val_path.open("wb") as val_file:
        for doc_count, doc in enumerate(iter_documents(data_path), start=1):
            ids = np.asarray([bos_id, *tokenizer.encode(doc, add_special_tokens=False).ids, eos_id], dtype=np.uint32)
            target = val_file if doc_count % 20 == 0 else train_file
            ids.tofile(target)
            if doc_count % 20 == 0:
                val_count += ids.size
            else:
                train_count += ids.size
            if doc_count % 10000 == 0:
                print(f"Tokenized {doc_count:,} documents")
    if train_count <= 1 or val_count <= 1:
        raise ValueError("Corpus needs enough documents for train and validation splits")
    print(f"Token cache: {train_count:,} train tokens, {val_count:,} validation tokens")
    return train_path, val_path


def get_batch(data, batch_size, block_size, device):
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    offsets = np.arange(block_size + 1)
    values = np.asarray(data[starts[:, None] + offsets[None, :]], dtype=np.int64)
    batch = torch.from_numpy(values.copy()).to(device, non_blocking=True)
    return batch[:, :-1], batch[:, 1:]


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, eval_batches, device):
    was_training = model.training
    model.eval()
    results = []
    for data in (train_data, val_data):
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(data, batch_size, block_size, device)
            logits = model(x)
            losses.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item())
        results.append(sum(losses) / len(losses))
    model.train(was_training)
    return results


def save_checkpoint(path, model, optimizer, scaler, step, best_loss, tokenizer_path, data_path,
                    precision, lr_schedule):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model_name": "Bob", "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng_state": capture_rng_state(),
        "model_config": asdict(model.config),
        "step": step, "best_val_loss": best_loss,
        "tokenizer_path": str(tokenizer_path), "data_path": str(data_path),
        "precision": precision, "lr_schedule": lr_schedule,
    }, temporary_path)
    temporary_path.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/TorchLM-v2-Bob-fixed"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--prepare-tokenizer", action="store_true")
    parser.add_argument("--steps", type=int, default=13000,
                        help="Total step; juga dipakai sebagai akhir cosine decay")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ff-dim", type=int, default=None,
                        help="Default: 1024 for SwiGLU, 1536 for GELU")
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--activation", choices=("gelu", "swiglu"), default="swiglu")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=6e-4, help="Peak LR setelah warmup")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="min_lr = ratio * peak LR")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--override-schedule", action="store_true",
                        help="Saat --resume: pakai --steps/--learning-rate/--warmup-steps/--min-lr-ratio "
                             "dari CLI, bukan dari checkpoint")
    parser.add_argument("--overwrite", action="store_true",
                        help="Izinkan run baru menimpa bob_latest.pt/bob_best.pt yang sudah ada")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=100,
                        help="Print training progress every N steps without running evaluation")
    parser.add_argument("--checkpoint-interval", type=int, default=1000,
                        help="Save resumable latest checkpoint every N training steps")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--best-checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--prompt", default="Indonesia adalah")
    parser.add_argument("--generate", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    return parser.parse_args()


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_loss_plot(csv_path, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, train_losses, val_losses = [], [], []

    if not csv_path.exists():
        return

    with csv_path.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            try:
                steps.append(int(row["step"]))
                train_losses.append(float(row["train_loss"]))
                val_losses.append(float(row["validation_loss"]))
            except (ValueError, KeyError, TypeError):
                continue

    if not steps:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, train_losses, label="Train Loss")
    ax.plot(steps, val_losses, label="Validation Loss")

    ax.set_title("Bob v2 (fixed) Training Loss")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Corpus not found: {args.data}")
    if not 300 <= args.vocab_size <= MAX_VOCAB_SIZE:
        raise ValueError(f"--vocab-size must be between 300 and {MAX_VOCAB_SIZE}")
    if args.steps < 1 or args.batch_size < 1 or args.block_size < 2:
        raise ValueError("steps/batch-size must be positive; block-size must be at least 2")
    if (args.eval_interval < 1 or args.eval_batches < 1
            or args.checkpoint_interval < 1 or args.log_interval < 1):
        raise ValueError("eval-interval, eval-batches, checkpoint-interval, and log-interval must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        raise ValueError("warmup-steps must be >= 0 and smaller than steps")
    # Patch C: validasi sampling di awal supaya tidak gagal setelah training selesai.
    validate_sampling(args.temperature, args.top_k, args.top_p, args.repetition_penalty, args.generate)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.require_gpu and device.type != "cuda":
        raise RuntimeError("No CUDA GPU found; enable a GPU runtime or omit --require-gpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint or args.output_dir / "bob_latest.pt"
    best_path = args.best_checkpoint or args.output_dir / "bob_best.pt"
    log_path = args.output_dir / "training.csv"
    # Patch D: jangan diam-diam menimpa checkpoint eksperimen lain.
    if not args.resume and not args.overwrite and (checkpoint_path.exists() or best_path.exists()):
        raise FileExistsError(
            f"Checkpoint sudah ada di {args.output_dir}. Pakai --resume, --output-dir lain, atau --overwrite."
        )

    tokenizer_path = args.tokenizer or args.output_dir / "tokenizer.json"
    if args.prepare_tokenizer or not tokenizer_path.exists():
        tokenizer = train_tokenizer(args.data, tokenizer_path, args.vocab_size)
        print(f"Tokenizer saved: {tokenizer_path} ({tokenizer.get_vocab_size():,} tokens)")
        if args.prepare_tokenizer:
            return
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.add_special_tokens([PAD_TOKEN, BOS_TOKEN, EOS_TOKEN])
    if tokenizer.get_vocab_size() > MAX_VOCAB_SIZE:
        raise ValueError(f"Tokenizer has {tokenizer.get_vocab_size()} tokens; maximum is {MAX_VOCAB_SIZE}")

    train_path, val_path = prepare_token_files(args.data, tokenizer, args.output_dir)
    train_data = np.memmap(train_path, dtype=np.uint32, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint32, mode="r")
    ff_dim = args.ff_dim if args.ff_dim is not None else (1024 if args.activation == "swiglu" else 1536)
    config = Config(vocab_size=tokenizer.get_vocab_size(), embed_dim=args.embed_dim,
                    nhead=args.num_heads, num_layers=args.num_layers, ff_dim=ff_dim,
                    max_len=args.block_size, dropout=args.dropout, activation=args.activation)
    (args.output_dir / "config.json").write_text(
        json.dumps({**asdict(config), "model_name": "Bob"}, indent=2), encoding="utf-8"
    )
    model = Bob(config).to(device)
    parameter_count = count_parameters(model)
    if parameter_count > MAX_PARAMETERS:
        raise ValueError(f"Model has {parameter_count:,} parameters; hard maximum is {MAX_PARAMETERS:,}")

    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay, use_fused=(device.type == "cuda"))
    amp_dtype = None
    if device.type == "cuda" and args.precision != "fp32":
        if args.precision == "bf16" or (args.precision == "auto" and torch.cuda.is_bf16_supported()):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("CUDA device does not support bf16")
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # Konfigurasi schedule dari CLI; pada resume bisa diganti oleh isi checkpoint (patch B).
    lr_schedule = {"max_lr": args.learning_rate, "min_lr": args.learning_rate * args.min_lr_ratio,
                   "warmup_steps": args.warmup_steps, "total_steps": args.steps}

    start_step, best_loss = 0, float("inf")
    if args.resume:
        checkpoint_data = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint_data.get("model_config") != asdict(config):
            raise ValueError("Checkpoint architecture/tokenizer config differs from this run")
        model.load_state_dict(checkpoint_data["model_state_dict"])
        optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
        start_step = int(checkpoint_data.get("step", 0))
        best_loss = float(checkpoint_data.get("best_val_loss", float("inf")))

        saved_schedule = checkpoint_data.get("lr_schedule")
        if saved_schedule and not args.override_schedule:
            if saved_schedule != lr_schedule:
                print(f"Resume: memakai LR schedule dari checkpoint {saved_schedule}; nilai CLI "
                      f"{lr_schedule} diabaikan (pakai --override-schedule untuk mengubahnya).")
            lr_schedule = dict(saved_schedule)
        elif saved_schedule and saved_schedule != lr_schedule:
            print(f"Resume: --override-schedule aktif. Schedule berubah {saved_schedule} -> {lr_schedule}")
        elif not saved_schedule:
            print("Resume: checkpoint tidak menyimpan LR schedule; memakai nilai CLI.")

        if "scaler_state_dict" in checkpoint_data and scaler.is_enabled():
            scaler.load_state_dict(checkpoint_data["scaler_state_dict"])
        elif scaler.is_enabled():
            print("Resume: checkpoint tanpa state GradScaler; scaler mulai dari awal.")

        if "rng_state" in checkpoint_data:
            restore_rng_state(checkpoint_data["rng_state"])
        else:
            seed = args.seed + start_step
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            print(f"Resume: checkpoint tanpa state RNG; reseed dengan seed={seed}.")

    max_lr, min_lr = lr_schedule["max_lr"], lr_schedule["min_lr"]
    warmup_steps, total_steps = lr_schedule["warmup_steps"], lr_schedule["total_steps"]
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup-steps must be >= 0 and smaller than total steps")

    print(f"PyTorch {torch.__version__} | Device: {device}")
    print(f"Model: Bob | Parameters: {parameter_count:,} ({parameter_count/1e6:.3f}M / 20M max)")
    print(f"Vocab: {config.vocab_size:,} (8,192 max) | Activation: {config.activation} | Dropout: {config.dropout}")
    print(f"LR: warmup {warmup_steps} -> peak {max_lr:g} -> cosine -> min {min_lr:g} @ step {total_steps}")
    print(f"Fused AdamW: {'on' if device.type == 'cuda' else 'off'} | Activation checkpointing: on")
    if args.resume:
        print(f"Resumed from step {start_step} ({args.resume})")
        if start_step >= total_steps:
            print("Catatan: step checkpoint sudah >= total steps; tidak ada training tambahan "
                  "(pakai --override-schedule --steps N untuk memperpanjang).")

    # Sanity check inisialisasi: loss awal harus dekat ln(vocab) ~ 9.01 untuk vocab 8192.
    if start_step == 0:
        model.eval()
        with torch.no_grad():
            x0, y0 = get_batch(train_data, min(args.batch_size, 8), args.block_size, device)
            init_loss = F.cross_entropy(model(x0).float().reshape(-1, config.vocab_size), y0.reshape(-1)).item()
        model.train()
        print(f"Initial loss: {init_loss:.4f} (expected ~ ln({config.vocab_size}) = {math.log(config.vocab_size):.4f})")

    fresh_log = prepare_log(log_path, resume=bool(args.resume))  # Patch D
    run_started = time.time()

    with log_path.open("a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if fresh_log:
            writer.writerow(CSV_HEADER)
        for step in range(start_step + 1, total_steps + 1):
            model.train()
            lr = get_lr(step, max_lr, min_lr, warmup_steps, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = get_batch(train_data, args.batch_size, args.block_size, device)
            optimizer.zero_grad(set_to_none=True)
            amp = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
            with amp:
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, config.vocab_size), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            scaler.step(optimizer)
            scaler.update()

            if step % args.eval_interval == 0 or step == total_steps:
                started = time.time()
                train_loss, val_loss = estimate_loss(model, train_data, val_data,
                                                     args.batch_size, args.block_size,
                                                     args.eval_batches, device)
                perplexity = math.exp(min(val_loss, 80.0))
                elapsed = time.time() - started
                elapsed_total = time.time() - run_started
                completed = max(1, step - start_step)
                speed = completed / max(elapsed_total, 1e-9)
                eta = (total_steps - step) / max(speed, 1e-9)

                print(
                    f"Step {step}/{total_steps} | "
                    f"train {train_loss:.4f} | val {val_loss:.4f} | "
                    f"ppl {perplexity:.2f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                    f"elapsed {format_duration(elapsed_total)} | "
                    f"ETA {format_duration(eta)}",
                    flush=True
                )

                writer.writerow([step, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{perplexity:.6g}",
                                 f"{elapsed:.2f}", f"{lr:.6e}", f"{grad_norm:.4f}"])
                log_file.flush()

                save_loss_plot(log_path, args.output_dir / "loss_curve.png")
                if val_loss < best_loss:
                    best_loss = val_loss
                    precision = str(amp_dtype) if amp_dtype else "fp32"
                    save_checkpoint(best_path, model, optimizer, scaler, step, best_loss,
                                    tokenizer_path, args.data, precision, lr_schedule)
            elif step % args.log_interval == 0:
                # Lightweight CLI progress only; does not run evaluation or save checkpoints.
                elapsed_total = time.time() - run_started
                completed = max(1, step - start_step)
                speed = completed / max(elapsed_total, 1e-9)
                eta = (total_steps - step) / max(speed, 1e-9)

                print(
                    f"Step {step}/{total_steps} | "
                    f"train {loss.item():.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                    f"elapsed {format_duration(elapsed_total)} | "
                    f"ETA {format_duration(eta)}",
                    flush=True
                )

            if step % args.checkpoint_interval == 0 or step == total_steps:
                precision = str(amp_dtype) if amp_dtype else "fp32"
                save_checkpoint(checkpoint_path, model, optimizer, scaler, step, best_loss,
                                tokenizer_path, args.data, precision, lr_schedule)
                print(f"Saved resumable checkpoint at step {step}: {checkpoint_path}")

    sample = model.generate(tokenizer, args.prompt, tokenizer.token_to_id(BOS_TOKEN),
                            tokenizer.token_to_id(EOS_TOKEN), args.generate,
                            args.temperature, args.top_k, args.top_p, args.repetition_penalty)
    (args.output_dir / "sample.txt").write_text(sample + "\n", encoding="utf-8")
    print(sample)


if __name__ == "__main__":
    main()
