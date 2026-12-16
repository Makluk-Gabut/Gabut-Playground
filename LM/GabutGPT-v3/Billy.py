import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # PyTorch >= 2.3
    from torch.nn.attention import sdpa_kernel, SDPBackend
    HAS_SDPA_KERNEL = True
except ImportError:
    HAS_SDPA_KERNEL = False


# --- 0. CONFIGURATION & REPRODUCIBILITY ---
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


@dataclass
class BillyConfig:
    # Model (~50.1M parameter dengan vocab 16384)
    vocab_size: int = 16384  # di-override dari tokenizer saat runtime
    block_size: int = 1024
    n_layer: int = 8
    n_head: int = 10  # head_dim = 640 / 10 = 64
    n_embd: int = 640
    ffn_hidden: int = 1728  # ~ 8/3 * n_embd, kelipatan 64 (SwiGLU)
    dropout: float = 0.0  # data besar & < 1 epoch -> tanpa dropout
    qk_norm: bool = True

    # Training
    batch_size: int = 8  # micro-batch
    grad_accum_steps: int = 8  # 8 * 8 * 1024 = 65.536 token / iterasi
    learning_rate: float = 5e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    max_iters: int = 15259  # 15.259 x 65.536 = ~1,0 miliar token (sebelumnya 8000 = ~524 juta)
    warmup_iters: int = 400
    eval_interval: int = 250
    eval_iters: int = 40
    log_interval: int = 20
    save_interval: int = 500
    sample_at_eval: bool = True
    compile: bool = True

    # Path
    data_dir: str = 'data'
    tokenizer_path: str = 'tokenizer.json'
    log_dir: str = 'logs'
    best_ckpt: str = 'billy_best.pt'
    latest_ckpt: str = 'billy_latest.pt'

    device: str = 'cuda' if torch.cuda.is_available() else (
        'mps' if torch.backends.mps.is_available() else 'cpu')


config = BillyConfig()
DATA_SIG = {}  # ciri urutan data (disimpan di checkpoint untuk mendeteksi data/batch yang berubah saat resume)

SAMPLE_PROMPTS = ["Indonesia adalah", "Jakarta merupakan", "Pada zaman dahulu kala,"]


# --- 1. TOKENIZER (BPE, dilatih lewat train_tokenizer.py) ---
class BPETokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)
        self.vocab_size = self.tok.get_vocab_size()
        self.eos_id = self.tok.token_to_id("<|eos|>")
        assert self.eos_id is not None, "token <|eos|> tidak ada di tokenizer"

    def encode(self, s):
        return self.tok.encode(s).ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True)


# --- 2. ARCHITECTURE ---
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight).type_as(x)  # dtype keluaran = dtype masukan


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos', emb.cos()[None, None], persistent=False)
        self.register_buffer('sin', emb.sin()[None, None], persistent=False)

    def forward(self, T, pos=0):
        return self.cos[:, :, pos:pos + T, :], self.sin[:, :, pos:pos + T, :]


def apply_rope(q, k, cos, sin):
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)
    h = q.size(-1) // 2
    q_rot = torch.cat((-q[..., h:], q[..., :h]), dim=-1)
    k_rot = torch.cat((-k[..., h:], k[..., :h]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


class CausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout_p = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.block_size)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cache=None, pos=0):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        cos, sin = self.rope(T, pos)
        q, k = apply_rope(q, k, cos, sin)

        is_causal = True
        if cache is not None:
            if cache['k'] is not None:  # decode: 1 token baru, lihat seluruh cache
                assert T == 1, "decode dengan cache hanya mendukung 1 token"
                k = torch.cat([cache['k'], k], dim=2)
                v = torch.cat([cache['v'], v], dim=2)
                is_causal = False
            cache['k'], cache['v'] = k, v

        # Flash / mem-efficient / math dipilih otomatis oleh SDPA (urutan prioritas bawaan).
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class SwiGLU(nn.Module):
    """FFN(x) = W3( SiLU(W1 x) * W2 x ) — W1 & W2 digabung jadi satu matmul."""

    def __init__(self, cfg):
        super().__init__()
        self.w12 = nn.Linear(cfg.n_embd, 2 * cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        gate, up = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(gate) * up))


class BillyBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cache=None, pos=0):
        x = x + self.attn(self.ln1(x), cache, pos)
        x = x + self.mlp(self.ln2(x))
        return x


class Billy(nn.Module):
    """Billy: Token -> Embedding -> N x Block -> RMSNorm -> LM Head (weight tying)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([BillyBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.token_emb.weight = self.head.weight

        self.apply(self._init_weights)
        for name, p in self.named_parameters():  # skala proyeksi residual (gaya GPT-2)
            if name.endswith('c_proj.weight') or name.endswith('w3.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, caches=None, pos=0):
        x = self.token_emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i], pos)
        x = self.ln_f(x)
        if targets is None:  # inferensi: cukup posisi terakhir
            x = x[:, [-1], :]
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    def configure_optimizer(self, lr, weight_decay):
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95),
                                 fused=torch.cuda.is_available())


# --- 3. PRECISION & BACKEND HELPERS ---
def get_amp_setup(device):
    """Return (autocast_ctx_factory, use_scaler). bf16 hanya di GPU Ampere+ (sm80+)."""
    if device == 'cuda':
        if torch.cuda.get_device_capability()[0] >= 8:
            dtype, use_scaler = torch.bfloat16, False
        else:  # T4 dll: fp16 + GradScaler
            dtype, use_scaler = torch.float16, True
        return (lambda: torch.autocast(device_type='cuda', dtype=dtype)), use_scaler
    return (lambda: nullcontext()), False


def probe_attention_backends():
    if not (HAS_SDPA_KERNEL and torch.cuda.is_available()):
        return
    hd = config.n_embd // config.n_head
    q = torch.randn(1, config.n_head, 128, hd, device='cuda', dtype=torch.float16)
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION),
                     ("mem-efficient", SDPBackend.EFFICIENT_ATTENTION)):
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, q, q, is_causal=True)
            print(f" Attention backend {name:<13}: tersedia")
        except RuntimeError:
            print(f" Attention backend {name:<13}: TIDAK tersedia di GPU ini")


# --- 4. CHECKPOINT SYSTEM ---
def save_checkpoint(model, optimizer, scheduler, scaler, step, loss, best_val, filename):
    state = {
        'step': step,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'scaler_state': scaler.state_dict(),
        'loss': loss,
        'best_val_loss': best_val,
        'config': asdict(config),
        'data_sig': DATA_SIG,
        'model_name': 'Billy',
    }
    tmp = filename + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, filename)  # atomic
    print(f" [Billy] Checkpoint tersimpan: {filename}")


def load_checkpoint(model, optimizer, scheduler, scaler, filename):
    if not os.path.exists(filename):
        return 0, float('inf')
    ckpt = torch.load(filename, map_location=config.device, weights_only=True)

    saved = ckpt.get('config', {})
    diff = [k for k in ('n_layer', 'n_head', 'n_embd', 'ffn_hidden', 'block_size', 'qk_norm')
            if k in saved and saved[k] != getattr(config, k)]
    if diff:
        print(f" [WARN] config checkpoint berbeda untuk: {', '.join(diff)} — arsitektur harus sama.")

    saved_sig = ckpt.get('data_sig')
    if saved_sig and saved_sig != DATA_SIG:
        print(" [WARN] urutan data berubah sejak checkpoint ini dibuat (ukuran data / batch / block_size berbeda): "
              "urutan acak-tanpa-pengulangan dimulai dari awal, bukan melanjutkan yang lama.")

    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    # Scaler hanya ada di GPU fp16 (T4). Checkpoint dari GPU bf16 (Ampere+) menyimpan state kosong,
    # dan memuatnya ke scaler aktif akan error -> lewati kalau kosong.
    if ckpt.get('scaler_state'):
        scaler.load_state_dict(ckpt['scaler_state'])
    print(f" [Billy] Melanjutkan dari step {ckpt['step']}, loss: {ckpt['loss']:.4f}")
    return ckpt['step'] + 1, ckpt.get('best_val_loss', float('inf'))


def load_weights(model, filename):
    ckpt = torch.load(filename, map_location=config.device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    return ckpt['step']


# --- 5. DATA LOADER (memmap) & EVALUASI ---
def load_bin(path):
    return np.memmap(path, dtype=np.uint16, mode='r')


def get_eval_batch(data, cfg):
    """Batch acak untuk evaluasi (train/val). Training sendiri memakai BlockSampler."""
    T = cfg.block_size
    ix = np.random.randint(0, len(data) - T - 1, size=cfg.batch_size)
    return to_device_xy(
        np.stack([data[i:i + T].astype(np.int64) for i in ix]),
        np.stack([data[i + 1:i + 1 + T].astype(np.int64) for i in ix]), cfg)


def to_device_xy(x, y, cfg):
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if cfg.device == 'cuda':
        return x.pin_memory().to('cuda', non_blocking=True), y.pin_memory().to('cuda', non_blocking=True)
    return x.to(cfg.device), y.to(cfg.device)


class BlockSampler:
    """Urutan data acak TANPA pengulangan dalam satu epoch, dan aman untuk resume.

    Data dipotong jadi blok sepanjang block_size. Urutan blok diacak sekali per epoch
    (seed tetap per epoch). Iterasi ke-N mengambil bagian ke-N dari urutan itu, jadi posisi
    data murni fungsi dari nomor iterasi: tidak ada state yang perlu disimpan, dan setelah
    resume urutannya persis melanjutkan (tanpa celah, tanpa pengulangan).
    Mulai epoch ke-2, batas blok digeser acak supaya potongan teks tidak persis sama.
    """

    def __init__(self, data, cfg, seed=SEED):
        self.data, self.cfg, self.seed = data, cfg, seed
        self.T, self.B, self.accum = cfg.block_size, cfg.batch_size, cfg.grad_accum_steps
        self.n_blocks = len(data) // self.T - 1  # -1: sisakan ruang untuk geser epoch & token target
        assert self.n_blocks >= 1, "data terlalu kecil untuk satu blok"
        self._epoch, self._perm, self._offset = None, None, 0

    @property
    def seqs_per_iter(self):
        return self.B * self.accum

    @property
    def iters_per_epoch(self):
        return self.n_blocks / self.seqs_per_iter

    def _load_epoch(self, epoch):
        if epoch != self._epoch:
            rng = np.random.default_rng([self.seed, epoch])
            self._offset = int(rng.integers(0, self.T)) if epoch > 0 else 0
            self._perm = rng.permutation(self.n_blocks)
            self._epoch = epoch

    def batch(self, it, micro):
        """Micro-batch ke-`micro` pada iterasi `it` (deterministik)."""
        base = (it * self.accum + micro) * self.B
        xs, ys = [], []
        for j in range(self.B):
            g = base + j
            self._load_epoch(g // self.n_blocks)
            start = self._offset + int(self._perm[g % self.n_blocks]) * self.T
            chunk = self.data[start:start + self.T + 1].astype(np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return to_device_xy(np.stack(xs), np.stack(ys), self.cfg)


@torch.no_grad()
def estimate_loss(model, splits, autocast_ctx):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            xb, yb = get_eval_batch(data, config)
            with autocast_ctx():
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


# --- 6. SAMPLING (KV cache, Top-K, Top-P, repetition penalty, no-repeat n-gram) ---
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=0.9,
             repetition_penalty=1.1, no_repeat_ngram_size=4, stream=True, autocast_ctx=None):
    autocast_ctx = autocast_ctx or (lambda: nullcontext())
    model.eval()
    dev = next(model.parameters()).device
    block = model.cfg.block_size

    ids = tokenizer.encode(prompt) or [tokenizer.eos_id]
    idx = torch.tensor([ids], dtype=torch.long, device=dev)

    def prefill(window):
        caches = [{'k': None, 'v': None} for _ in model.blocks]
        with autocast_ctx():
            logits, _ = model(window, caches=caches, pos=0)
        return caches, logits[:, -1, :], window.size(1)

    caches, logits, pos = prefill(idx[:, -(block - 1):])
    gen_ids, printed = [], 0
    if stream:
        print(prompt, end='', flush=True)

    for _ in range(max_new_tokens):
        logits = logits.float()

        if repetition_penalty != 1.0:
            recent = idx[:, -256:]
            score = logits.gather(1, recent)
            score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
            logits = logits.scatter(1, recent, score)

        if no_repeat_ngram_size > 1:
            n = no_repeat_ngram_size
            toks = idx[0].tolist()
            if len(toks) >= n:
                prefix = toks[-(n - 1):]
                banned = {toks[i + n - 1] for i in range(len(toks) - n + 1)
                          if toks[i:i + n - 1] == prefix}
                if banned:
                    logits[:, list(banned)] = -float('inf')

        if temperature <= 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], -float('inf'))
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs_sorted = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs_sorted, dim=-1)
                remove_sorted = (cum - probs_sorted) > top_p
                remove = torch.zeros_like(remove_sorted).scatter(1, sorted_idx, remove_sorted)
                logits = logits.masked_fill(remove, -float('inf'))
            next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

        t = next_token.item()
        if t == tokenizer.eos_id:
            break
        idx = torch.cat((idx, next_token), dim=1)
        gen_ids.append(t)

        if stream:  # decode seluruh hasil; tahan output jika karakter UTF-8 belum lengkap
            text = tokenizer.decode(gen_ids)
            if not text.endswith('\ufffd'):
                print(text[printed:], end='', flush=True)
                printed = len(text)

        if pos >= block:  # cache penuh -> bangun ulang dari separuh konteks terakhir
            caches, logits, pos = prefill(idx[:, -(block // 2):])
        else:
            with autocast_ctx():
                logits, _ = model(next_token, caches=caches, pos=pos)
            logits = logits[:, -1, :]
            pos += 1

    text = tokenizer.decode(gen_ids)
    if stream:
        print(text[printed:])
    return prompt + text


def sample_prompts(model, tokenizer, step, autocast_ctx):
    os.makedirs(config.log_dir, exist_ok=True)
    path = os.path.join(config.log_dir, 'samples.txt')
    with open(path, 'a', encoding='utf-8') as f:
        f.write(f"\n===== step {step} =====\n")
        for i, p in enumerate(SAMPLE_PROMPTS):
            try:
                txt = generate(model, tokenizer, p, max_new_tokens=80, stream=False,
                               autocast_ctx=autocast_ctx)
            except Exception as e:  # sampel tidak boleh mematikan training
                txt = f"[error: {e}]"
            f.write(txt + "\n---\n")
            if i == 0:
                print(f" Sampel: {txt[:160]!r}")


# --- 7. MAIN ---
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--max_iters', type=int, default=None)
    ap.add_argument('--no_compile', action='store_true')
    ap.add_argument('--generate_only', action='store_true')
    ap.add_argument('--prompt', default="Indonesia adalah")
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--max_new_tokens', type=int, default=200)
    return ap.parse_args()


def fmt(x, spec):
    return "" if x is None else format(x, spec)


if __name__ == "__main__":
    args = parse_args()
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.tokenizer:
        config.tokenizer_path = args.tokenizer
    if args.max_iters:
        config.max_iters = args.max_iters
    if args.no_compile:
        config.compile = False

    print("=" * 60)
    print(" Billy — Training Engine")
    print("=" * 60)

    if not os.path.exists(config.tokenizer_path):
        sys.exit(f" [ERROR] Tokenizer '{config.tokenizer_path}' tidak ada. "
                 f"Jalankan train_tokenizer.py dulu.")
    tokenizer = BPETokenizer(config.tokenizer_path)
    config.vocab_size = tokenizer.vocab_size
    if config.vocab_size % 64 != 0:
        print(f" [WARN] vocab {config.vocab_size} bukan kelipatan 64.")

    autocast_ctx, use_scaler = get_amp_setup(config.device)
    model = Billy(config).to(config.device)

    # ---- Mode generate saja ----
    if args.generate_only:
        path = config.best_ckpt if os.path.exists(config.best_ckpt) else config.latest_ckpt
        if not os.path.exists(path):
            sys.exit(" [ERROR] Tidak ada checkpoint.")
        step = load_weights(model, path)
        print(f" Memuat {path} (step {step})\n")
        generate(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
                 temperature=args.temperature, autocast_ctx=autocast_ctx)
        sys.exit(0)

    # ---- Data ----
    train_path = os.path.join(config.data_dir, 'train.bin')
    val_path = os.path.join(config.data_dir, 'val.bin')
    if not (os.path.exists(train_path) and os.path.exists(val_path)):
        sys.exit(f" [ERROR] {train_path} / {val_path} tidak ada. Jalankan prepare_data.py dulu.")
    train_data, val_data = load_bin(train_path), load_bin(val_path)
    min_len = config.block_size + 2
    if len(train_data) < min_len or len(val_data) < min_len:
        sys.exit(f" [ERROR] Data terlalu kecil (train {len(train_data):,}, val {len(val_data):,}).")

    sampler = BlockSampler(train_data, config)
    DATA_SIG.update({'n_blocks': sampler.n_blocks, 'seqs_per_iter': sampler.seqs_per_iter,
                     'block_size': config.block_size})

    meta_path = os.path.join(config.data_dir, 'meta.json')
    tokens_per_byte = None
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        tokens_per_byte = meta.get('val_tokens_per_byte')
        if meta.get('vocab_size') not in (None, config.vocab_size):
            sys.exit(f" [ERROR] vocab data ({meta.get('vocab_size')}) != tokenizer ({config.vocab_size}). "
                     f"Jalankan ulang prepare_data.py dengan tokenizer ini.")

    # ---- Optimizer, scheduler, compile ----
    optimizer = model.configure_optimizer(config.learning_rate, config.weight_decay)

    def lr_lambda(it):
        if it < config.warmup_iters:
            return (it + 1) / config.warmup_iters
        p = min(1.0, (it - config.warmup_iters) / max(1, config.max_iters - config.warmup_iters))
        return config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    start_step, best_val_loss = load_checkpoint(
        model, optimizer, scheduler, scaler, config.latest_ckpt)

    if start_step > 0:
        # Setelah resume, config SEKARANG yang jadi acuan (LR, weight decay, max_iters),
        # bukan nilai lama yang tersimpan di checkpoint.
        scheduler.base_lrs = [config.learning_rate] * len(optimizer.param_groups)
        for g, wd in zip(optimizer.param_groups, (config.weight_decay, 0.0)):
            g['initial_lr'] = config.learning_rate
            g['weight_decay'] = wd
            g['lr'] = config.learning_rate * lr_lambda(scheduler.last_epoch)
        # Seed baru, supaya batch acak tidak mengulang urutan yang sama dengan awal run sebelumnya.
        set_seed(SEED + start_step)

    use_compile = (config.compile and config.device == 'cuda' and hasattr(torch, 'compile')
                   and not sys.platform.startswith('win'))
    train_model = torch.compile(model) if use_compile else model  # model mentah tetap dipakai utk eval/generate

    tokens_per_iter = config.batch_size * config.grad_accum_steps * config.block_size
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    planned_tokens = config.max_iters * tokens_per_iter
    planned_epochs = config.max_iters / sampler.iters_per_epoch
    print(f" Params : {param_count:.2f}M (embedding {config.vocab_size * config.n_embd / 1e6:.2f}M, tied)")
    print(f" Device : {config.device} compile={use_compile} fp16-scaler={use_scaler}")
    print(f" Data   : train {len(train_data):,} tok | val {len(val_data):,} tok")
    print(f" Batch  : {config.batch_size} x {config.grad_accum_steps} accum x {config.block_size} "
          f"= {tokens_per_iter:,} tok/iter")
    print(f" Target : {config.max_iters} iter = {planned_tokens / 1e6:,.0f}M token "
          f"({planned_epochs:.3f} epoch; 1 epoch = {sampler.iters_per_epoch:,.0f} iter, urutan acak tanpa pengulangan)")
    if planned_epochs > 1.1 and config.dropout == 0.0:
        print(f" [WARN] rencana {planned_epochs:.2f} epoch, padahal dropout=0.0 "
              f"(diasumsikan sekitar 1 epoch). Tambah data atau pertimbangkan dropout.")
    elif planned_epochs > 1.0:
        extra = config.max_iters - sampler.iters_per_epoch
        print(f" [INFO] {extra:,.0f} iterasi terakhir memutar ulang data dengan urutan acak baru (epoch ke-2).")
    probe_attention_backends()
    print("=" * 60 + "\n")

    # ---- Logging ----
    os.makedirs(config.log_dir, exist_ok=True)
    csv_path = os.path.join(config.log_dir, 'train_log.csv')
    new_csv = not os.path.exists(csv_path)
    csv_f = open(csv_path, 'a')
    if new_csv:
        csv_f.write("step,kind,train_loss,val_loss,val_bpb,lr,grad_norm,tok_per_s\n")

    def log_row(step, kind, train_loss=None, val_loss=None, bpb=None, lr=None, gn=None, tps=None):
        csv_f.write(f"{step},{kind},{fmt(train_loss, '.5f')},{fmt(val_loss, '.5f')},{fmt(bpb, '.5f')},"
                    f"{fmt(lr, '.3e')},{fmt(gn, '.4f')},{fmt(tps, '.0f')}\n")
        csv_f.flush()

    if start_step >= config.max_iters:
        print(f" [INFO] step {start_step} sudah >= max_iters ({config.max_iters}); "
              f"naikkan --max_iters untuk melanjutkan.")

    it, last_loss = start_step, float('nan')
    done_step = start_step - 1  # iterasi terakhir yang update-nya benar-benar selesai
    run_loss = torch.zeros((), device=config.device)
    run_n = 0
    t_log = time.time()
    gn = torch.zeros(())

    try:
        for it in range(start_step, config.max_iters):
            model.train()
            optimizer.zero_grad(set_to_none=True)

            step_loss = torch.zeros((), device=config.device)
            for micro in range(config.grad_accum_steps):
                xb, yb = sampler.batch(it, micro)
                with autocast_ctx():
                    _, loss = train_model(xb, yb)
                loss = loss / config.grad_accum_steps
                step_loss += loss.detach()
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            done_step = it
            run_loss += step_loss
            run_n += 1

            # -- log ringan (satu sync per log_interval) --
            if it % config.log_interval == 0:
                avg = (run_loss / run_n).item()
                gn_v = float(gn)
                dt = time.time() - t_log
                tps = run_n * tokens_per_iter / max(dt, 1e-9)
                eta_h = (config.max_iters - it - 1) * tokens_per_iter / max(tps, 1) / 3600
                lr_now = scheduler.get_last_lr()[0]
                last_loss = avg
                print(f" it {it:>6} | loss {avg:.4f} | gnorm {gn_v:6.2f} | lr {lr_now:.2e} "
                      f"| {tps:,.0f} tok/s | ETA {eta_h:.1f} jam")
                if not math.isfinite(gn_v) or gn_v > 10:
                    print(f" [WARN] grad norm {gn_v:.2f} — cek stabilitas (LR terlalu tinggi / data rusak?)")
                log_row(it, 'step', train_loss=avg, lr=lr_now, gn=gn_v, tps=tps)
                run_loss.zero_()
                run_n = 0
                t_log = time.time()

            # -- evaluasi --
            if it % config.eval_interval == 0 or it == config.max_iters - 1:
                losses = estimate_loss(model, {'train': train_data, 'val': val_data}, autocast_ctx)
                bpb = losses['val'] / math.log(2) * tokens_per_byte if tokens_per_byte else None
                lr_now = scheduler.get_last_lr()[0]
                bpb_s = f" | BPB {bpb:.4f}" if bpb else ""
                print(f" [EVAL] it {it:>6} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                      f"| PPL {math.exp(losses['val']):.2f}{bpb_s}")
                log_row(it, 'eval', train_loss=losses['train'], val_loss=losses['val'], bpb=bpb, lr=lr_now)

                if losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    save_checkpoint(model, optimizer, scheduler, scaler,
                                    it, losses['val'], best_val_loss, config.best_ckpt)
                if config.sample_at_eval:
                    sample_prompts(model, tokenizer, it, autocast_ctx)
                model.train()
                run_loss.zero_()
                run_n = 0
                t_log = time.time()  # waktu eval tidak dihitung ke throughput

            if it > 0 and it % config.save_interval == 0:
                save_checkpoint(model, optimizer, scheduler, scaler,
                                it, last_loss, best_val_loss, config.latest_ckpt)

    except KeyboardInterrupt:
        print("\n [Billy] Interrupted — menyimpan checkpoint terakhir...")

    # Simpan hanya kalau ada iterasi yang selesai. step = iterasi terakhir yang SELESAI
    # (bukan iterasi yang terpotong), supaya scheduler dan nomor step tetap sinkron saat resume.
    if done_step >= start_step:
        save_checkpoint(model, optimizer, scheduler, scaler,
                        done_step, last_loss, best_val_loss, config.latest_ckpt)
    csv_f.close()

    # ---- Tes generasi dengan model TERBAIK ----
    if os.path.exists(config.best_ckpt):
        step = load_weights(model, config.best_ckpt)
        print(f" [Billy] Memuat checkpoint terbaik (step {step})")
        print("\n" + "=" * 60)
        print(" Billy — Text Generation Test")
        print("=" * 60)
        for p in SAMPLE_PROMPTS:
            generate(model, tokenizer, p, max_new_tokens=120, autocast_ctx=autocast_ctx)
            print("-" * 40)
