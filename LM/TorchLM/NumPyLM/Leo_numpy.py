"""Fresh-training NumPy implementation of the TorchLM Leo model.

No PyTorch import or PyTorch checkpoint loading is used. The forward pass,
backpropagation, AdamW update, RoPE, and sampling are implemented with NumPy.
The Hugging Face `tokenizers` package is used to read/train the existing BPE
JSON tokenizer.

Example:
  python Leo_numpy.py --data shakespeare.txt --tokenizer nanolm_bpe_2k.json \
      --steps 12000 --checkpoint runs/leo_numpy_latest.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError as exc:
    raise SystemExit("Install dependencies with: python -m pip install -r requirements.txt") from exc


DEFAULT_CONFIG = {"embed_dim": 128, "nhead": 4, "num_layers": 10,
                  "ff_dim": 512, "max_len": 128, "dropout": 0.1}


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def gelu_backward(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    derivative = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * c * (1.0 + 3.0 * 0.044715 * x**2)
    return grad * derivative


def linear_backward(x: np.ndarray, w: np.ndarray, grad: np.ndarray):
    return grad @ w.T, x.reshape(-1, x.shape[-1]).T @ grad.reshape(-1, grad.shape[-1]), grad.reshape(-1, grad.shape[-1]).sum(axis=0)


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    inv = 1.0 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps)
    xhat = centered * inv
    return xhat * gamma + beta, (xhat, inv, gamma)


def layer_norm_backward(grad: np.ndarray, cache):
    xhat, inv, gamma = cache
    width = grad.shape[-1]
    axes = tuple(range(grad.ndim - 1))
    dgamma = np.sum(grad * xhat, axis=axes)
    dbeta = np.sum(grad, axis=axes)
    dxhat = grad * gamma
    dx = (inv / width) * (width * dxhat - dxhat.sum(axis=-1, keepdims=True)
                          - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True))
    return dx, dgamma, dbeta


def rotate_pairs(x: np.ndarray) -> np.ndarray:
    pair = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return np.stack((-pair[..., 1], pair[..., 0]), axis=-1).reshape(x.shape)


def inverse_rotate_pairs(x: np.ndarray) -> np.ndarray:
    pair = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return np.stack((pair[..., 1], -pair[..., 0]), axis=-1).reshape(x.shape)


def rope_tables(seq_len: int, head_dim: int):
    # Intentionally matches Leo.py's existing angle layout and adjacent-pair rotation.
    inv = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    half = np.arange(seq_len, dtype=np.float64)[:, None] * inv[None, :]
    angles = np.concatenate((half, half), axis=-1)[None, None, :, :]
    return np.cos(angles), np.sin(angles)


def rope_apply(x, cos, sin):
    return x * cos + rotate_pairs(x) * sin


def rope_backward(grad, cos, sin):
    return grad * cos + inverse_rotate_pairs(grad) * sin


def apply_dropout(x, p: float, training: bool, rng: np.random.Generator):
    if not training or p <= 0:
        return x, None
    keep = 1.0 - p
    mask = (rng.random(x.shape) < keep).astype(x.dtype) / keep
    return x * mask, mask


class LeoNumpy:
    """Leo-shaped decoder Transformer with manually implemented gradients."""

    def __init__(self, vocab_size: int, config: dict[str, Any], seed: int = 1337):
        self.vocab_size = int(vocab_size)
        self.config = dict(config)
        self.d = int(config["embed_dim"])
        self.heads = int(config["nhead"])
        self.layers = int(config["num_layers"])
        self.ff = int(config["ff_dim"])
        self.max_len = int(config["max_len"])
        self.dropout_p = float(config["dropout"])
        if self.d % self.heads or (self.d // self.heads) % 2:
            raise ValueError("embed_dim / nhead must be an even head dimension")
        self.hd = self.d // self.heads
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self._init_params()

    def _init_weight(self, name: str, fan_in: int, fan_out: int):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        self.params[name] = self.rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)

    def _init_params(self):
        self.params["embedding"] = self.rng.normal(0, 0.02, (self.vocab_size, self.d)).astype(np.float32)
        self.params["final_gamma"] = np.ones(self.d, dtype=np.float32)
        self.params["final_beta"] = np.zeros(self.d, dtype=np.float32)
        for i in range(self.layers):
            p = f"blocks.{i}."
            for name in ("ln1_gamma", "ln2_gamma"):
                self.params[p + name] = np.ones(self.d, dtype=np.float32)
            for name in ("ln1_beta", "ln2_beta"):
                self.params[p + name] = np.zeros(self.d, dtype=np.float32)
            self._init_weight(p + "qkv_w", self.d, 3 * self.d)
            self.params[p + "qkv_b"] = np.zeros(3 * self.d, dtype=np.float32)
            self._init_weight(p + "out_w", self.d, self.d)
            self.params[p + "out_b"] = np.zeros(self.d, dtype=np.float32)
            self._init_weight(p + "ff1_w", self.d, self.ff)
            self.params[p + "ff1_b"] = np.zeros(self.ff, dtype=np.float32)
            self._init_weight(p + "ff2_w", self.ff, self.d)
            self.params[p + "ff2_b"] = np.zeros(self.d, dtype=np.float32)

    def _block(self, x, index: int, training: bool):
        p = f"blocks.{index}."
        n1, n1c = layer_norm(x, self.params[p + "ln1_gamma"], self.params[p + "ln1_beta"])
        b, t, _ = n1.shape
        qkv = (n1 @ self.params[p + "qkv_w"] + self.params[p + "qkv_b"])
        qkv = qkv.reshape(b, t, 3, self.heads, self.hd).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = rope_tables(t, self.hd)
        qr, kr = rope_apply(q, cos, sin), rope_apply(k, cos, sin)
        scores = qr @ kr.transpose(0, 1, 3, 2) / math.sqrt(self.hd)
        causal = np.triu(np.ones((t, t), dtype=bool), 1)
        scores = np.where(causal[None, None], -1e30, scores)
        probs = softmax(scores)
        context = probs @ v
        merged = context.transpose(0, 2, 1, 3).reshape(b, t, self.d)
        attn_pre = merged @ self.params[p + "out_w"] + self.params[p + "out_b"]
        attn, attn_mask = apply_dropout(attn_pre, self.dropout_p, training, self.rng)
        residual = x + attn
        n2, n2c = layer_norm(residual, self.params[p + "ln2_gamma"], self.params[p + "ln2_beta"])
        ff_pre = n2 @ self.params[p + "ff1_w"] + self.params[p + "ff1_b"]
        ff_act = gelu(ff_pre)
        ff_pre2 = ff_act @ self.params[p + "ff2_w"] + self.params[p + "ff2_b"]
        ff, ff_mask = apply_dropout(ff_pre2, self.dropout_p, training, self.rng)
        cache = (x, n1, n1c, q, k, v, qr, kr, cos, sin, probs, context, merged,
                 attn_mask, residual, n2, n2c, ff_pre, ff_act, ff_mask)
        return residual + ff, cache

    def forward(self, token_ids: np.ndarray, training: bool = False, return_cache: bool = False):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[1] > self.max_len:
            raise ValueError(f"Input must be [batch, time] with time <= {self.max_len}")
        x = self.params["embedding"][ids]
        caches = []
        for i in range(self.layers):
            x, cache = self._block(x, i, training)
            if return_cache:
                caches.append(cache)
        final, final_cache = layer_norm(x, self.params["final_gamma"], self.params["final_beta"])
        logits = final @ self.params["embedding"].T  # tied LM head
        return (logits, (ids, caches, final_cache, final)) if return_cache else logits

    def loss_and_backward(self, x: np.ndarray, targets: np.ndarray):
        logits, (ids, caches, final_cache, final) = self.forward(x, True, True)
        b, t, vsize = logits.shape
        flat = logits.reshape(-1, vsize).astype(np.float64)
        target = targets.reshape(-1).astype(np.int64)
        probs = softmax(flat)
        loss = -np.log(np.maximum(probs[np.arange(target.size), target], 1e-30)).mean()
        dlogits = probs
        dlogits[np.arange(target.size), target] -= 1.0
        dlogits = (dlogits / target.size).reshape(b, t, vsize).astype(np.float32)
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["embedding"] += dlogits.reshape(-1, vsize).T @ final.reshape(-1, self.d)
        dx = dlogits @ self.params["embedding"]
        dx, grads["final_gamma"], grads["final_beta"] = layer_norm_backward(dx, final_cache)

        for i in reversed(range(self.layers)):
            (x0, n1, n1c, q, k, v, qr, kr, cos, sin, probs_attn, context, merged,
             attn_mask, residual, n2, n2c, ff_pre, ff_act, ff_mask) = caches[i]
            p = f"blocks.{i}."
            dff2 = dx if ff_mask is None else dx * ff_mask
            dff_act, grads[p + "ff2_w"], grads[p + "ff2_b"] = linear_backward(ff_act, self.params[p + "ff2_w"], dff2)
            dff_pre = gelu_backward(ff_pre, dff_act @ self.params[p + "ff2_w"].T)
            dn2, grads[p + "ff1_w"], grads[p + "ff1_b"] = linear_backward(n2, self.params[p + "ff1_w"], dff_pre)
            dres_ln, grads[p + "ln2_gamma"], grads[p + "ln2_beta"] = layer_norm_backward(dn2, n2c)
            dresidual = dx + dres_ln

            dattno = dresidual if attn_mask is None else dresidual * attn_mask
            dmerged, grads[p + "out_w"], grads[p + "out_b"] = linear_backward(merged, self.params[p + "out_w"], dattno)
            dcontext = dmerged.reshape(b, t, self.heads, self.hd).transpose(0, 2, 1, 3)
            dp = dcontext @ v.transpose(0, 1, 3, 2)
            dv = probs_attn.transpose(0, 1, 3, 2) @ dcontext
            ds = probs_attn * (dp - np.sum(dp * probs_attn, axis=-1, keepdims=True)) / math.sqrt(self.hd)
            dqr = ds @ kr
            dkr = ds.transpose(0, 1, 3, 2) @ qr
            dq = rope_backward(dqr, cos, sin)
            dk = rope_backward(dkr, cos, sin)
            # [B,H,T,D] -> [B,T,3,H,D], matching forward's QKV packing.
            dqkv = np.stack((dq, dk, dv), axis=2).transpose(1, 3, 2, 0, 4).reshape(b, t, 3 * self.d)
            dn1, grads[p + "qkv_w"], grads[p + "qkv_b"] = linear_backward(n1, self.params[p + "qkv_w"], dqkv)
            dx_attn, grads[p + "ln1_gamma"], grads[p + "ln1_beta"] = layer_norm_backward(dn1, n1c)
            dx = dresidual + dx_attn
        np.add.at(grads["embedding"], ids.reshape(-1), dx.reshape(-1, self.d))
        return float(loss), grads

    @staticmethod
    def grad_norm(grads):
        return math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))

    def generate(self, tokenizer: Tokenizer, prompt: str, max_new_tokens=200,
                 temperature=0.8, top_k=40, seed=None):
        if temperature <= 0 or max_new_tokens < 0:
            raise ValueError("temperature must be positive and max_new_tokens non-negative")
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt).ids or [0]
        eos = tokenizer.token_to_id("<|eos|>")
        for _ in range(max_new_tokens):
            x = np.asarray([ids[-self.max_len:]], dtype=np.int64)
            scores = self.forward(x)[0, -1].astype(np.float64) / temperature
            if top_k > 0:
                k = min(top_k, scores.size)
                scores[scores < np.partition(scores, -k)[-k]] = -np.inf
            next_id = int(rng.choice(scores.size, p=softmax(scores)))
            ids.append(next_id)
            if eos is not None and next_id == eos:
                break
        return tokenizer.decode(ids, skip_special_tokens=True)

    def save(self, path: Path, optimizer, step: int, best_loss: float, args):
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"step": step, "best_val_loss": best_loss, "vocab_size": self.vocab_size,
                    "config": self.config, "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay}
        arrays = {"metadata": np.asarray(json.dumps(metadata))}
        arrays.update({"param::" + k: v for k, v in self.params.items()})
        arrays.update(optimizer.state_arrays())
        temp = path.with_name(path.name + ".tmp.npz")
        np.savez(temp, **arrays)
        temp.replace(path)

    def load(self, path: Path, optimizer):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
            if meta["vocab_size"] != self.vocab_size or meta["config"] != self.config:
                raise ValueError("Checkpoint configuration/tokenizer vocabulary mismatch")
            for k, v in self.params.items():
                v[...] = data["param::" + k]
            optimizer.load_state_arrays(data)
        return int(meta["step"]), float(meta["best_val_loss"])


class AdamW:
    def __init__(self, params, lr, weight_decay, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.lr, self.weight_decay = params, lr, weight_decay
        self.beta1, self.beta2, self.eps, self.step_count = beta1, beta2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads):
        self.step_count += 1
        c1, c2 = 1 - self.beta1**self.step_count, 1 - self.beta2**self.step_count
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g * g
            p *= 1.0 - self.lr * self.weight_decay
            p -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)

    def state_arrays(self):
        out = {"optimizer::step": np.asarray(self.step_count, dtype=np.int64)}
        out.update({"optimizer::m::" + k: v for k, v in self.m.items()})
        out.update({"optimizer::v::" + k: v for k, v in self.v.items()})
        return out

    def load_state_arrays(self, data):
        self.step_count = int(data["optimizer::step"].item())
        for k in self.params:
            self.m[k][...] = data["optimizer::m::" + k]
            self.v[k][...] = data["optimizer::v::" + k]


def train_tokenizer(text: str, path: Path, vocab_size: int):
    if vocab_size < 300:
        raise ValueError("vocab-size must be at least 300 for byte-level BPE")
    tok = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.ByteLevel()])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["[UNK]", "<|eos|>"])
    tok.train_from_iterator([text], trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return tok


def get_batch(data, batch_size, block_size, rng):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    ix = starts[:, None] + np.arange(block_size + 1)[None, :]
    batch = data[ix]
    return batch[:, :-1], batch[:, 1:]


def evaluate(model, train_data, val_data, batch_size, block_size, n_batches, rng):
    result = []
    for data in (train_data, val_data):
        losses = []
        for _ in range(n_batches):
            x, y = get_batch(data, batch_size, block_size, rng)
            logits = model.forward(x).reshape(-1, model.vocab_size).astype(np.float64)
            p = softmax(logits)
            target = y.reshape(-1)
            losses.append(float(-np.log(np.maximum(p[np.arange(target.size), target], 1e-30)).mean()))
        result.append(float(np.mean(losses)))
    return result


def main():
    p = argparse.ArgumentParser(description="Train Leo from scratch using NumPy.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("nanolm_bpe_2k.json"))
    p.add_argument("--vocab-size", type=int, default=2000)
    p.add_argument("--prepare-tokenizer", action="store_true")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/leo_numpy_latest.npz"))
    p.add_argument("--best-checkpoint", type=Path, default=Path("runs/leo_numpy_best.npz"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--prompt", default="To be, or not to be:")
    p.add_argument("--generate", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-csv", type=Path, default=Path("runs/leo_numpy_training.csv"))
    args = p.parse_args()
    text = args.data.read_text(encoding="utf-8")
    if args.prepare_tokenizer:
        tok = train_tokenizer(text, args.tokenizer, args.vocab_size)
        print(f"Tokenizer saved to {args.tokenizer} (vocabulary {tok.get_vocab_size():,})")
        return
    if not args.tokenizer.is_file():
        p.error(f"Tokenizer not found: {args.tokenizer}; use --prepare-tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = np.asarray(tok.encode(text).ids, dtype=np.int32)
    eos = tok.token_to_id("<|eos|>")
    if eos is not None:
        ids = np.append(ids, eos)
    if len(ids) <= args.block_size + 1:
        p.error("Corpus is too short for block-size")
    split = int(0.9 * len(ids))
    train, val = ids[:split], ids[split:]
    if len(val) <= args.block_size + 1:
        p.error("Validation split is too short for block-size")
    config = dict(DEFAULT_CONFIG, max_len=args.block_size)
    model = LeoNumpy(tok.get_vocab_size(), config, args.seed)
    optimizer = AdamW(model.params, args.learning_rate, args.weight_decay)
    start, best = (0, float("inf"))
    if args.resume:
        start, best = model.load(args.resume, optimizer)
        print(f"Resumed at step {start} from {args.resume}")
    rng = np.random.default_rng(args.seed + start)
    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.log_csv.exists() or start == 0
    with args.log_csv.open("w" if write_header else "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["step", "train_loss", "val_loss", "val_perplexity", "grad_norm", "elapsed_seconds"])
        t0 = time.time()
        nparams = sum(v.size for v in model.params.values()) + model.vocab_size * model.d
        print(f"NumPy CPU | tokens={len(ids):,} | vocab={tok.get_vocab_size():,} | trainable parameters={nparams:,}")
        for step in range(start + 1, args.steps + 1):
            x, y = get_batch(train, args.batch_size, args.block_size, rng)
            loss, grads = model.loss_and_backward(x, y)
            norm = LeoNumpy.grad_norm(grads)
            if norm > 1.0:
                scale = 1.0 / (norm + 1e-12)
                for g in grads.values():
                    g *= scale
            optimizer.step(grads)
            if step == 1 or step % args.eval_interval == 0 or step == args.steps:
                train_loss, val_loss = evaluate(model, train, val, args.batch_size, args.block_size, args.eval_batches, rng)
                elapsed = time.time() - t0
                ppl = math.exp(min(val_loss, 20.0))
                print(f"step {step}/{args.steps} | train {train_loss:.4f} | val {val_loss:.4f} | ppl {ppl:.2f} | grad {norm:.4f} | {elapsed:.1f}s")
                writer.writerow([step, train_loss, val_loss, ppl, norm, elapsed])
                f.flush()
                if val_loss < best:
                    best = val_loss
                    model.save(args.best_checkpoint, optimizer, step, best, args)
                    print(f"Best checkpoint: {args.best_checkpoint}")
            if step % 500 == 0:
                model.save(args.checkpoint, optimizer, step, best, args)
        model.save(args.checkpoint, optimizer, args.steps, best, args)
    print(f"Latest checkpoint: {args.checkpoint}")
    print(model.generate(tok, args.prompt, args.generate, args.temperature, args.top_k, args.seed))


if __name__ == "__main__":
    main()
