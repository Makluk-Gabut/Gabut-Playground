"""NumPy-only training edition of Leo, based on LM/TorchLM/Leo.py.

This is a fresh-training implementation. It does not load PyTorch .pt checkpoints.
The Transformer forward pass, backward pass, AdamW optimizer, and sampling are
implemented with NumPy; `tokenizers` is used only for the existing BPE format.

Examples:
    python Leo_numpy.py --data corpus.txt --tokenizer nanolm_bpe_2k.json
    python Leo_numpy.py --data corpus.txt --prepare-tokenizer --tokenizer nanolm_bpe_2k.json
    python Leo_numpy.py --data corpus.txt --tokenizer nanolm_bpe_2k.json --resume runs/leo_numpy_latest.npz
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
    raise SystemExit("Missing dependency: pip install tokenizers") from exc


DEFAULT_CONFIG = {
    "embed_dim": 128,
    "nhead": 4,
    "num_layers": 10,
    "ff_dim": 512,
    "max_len": 128,
    "dropout": 0.1,
}


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU approximation (tanh form), avoiding a SciPy dependency."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def gelu_backward(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x**2)
    derivative = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du
    return grad * derivative


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w + b


def linear_backward(x: np.ndarray, w: np.ndarray, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x2, g2 = x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1])
    return grad @ w.T, x2.T @ g2, g2.sum(axis=0)


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    inv_std = 1.0 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps)
    xhat = centered * inv_std
    return xhat * gamma + beta, (xhat, inv_std, gamma)


def layer_norm_backward(grad: np.ndarray, cache):
    xhat, inv_std, gamma = cache
    width = grad.shape[-1]
    axes = tuple(range(grad.ndim - 1))
    dgamma = np.sum(grad * xhat, axis=axes)
    dbeta = np.sum(grad, axis=axes)
    dxhat = grad * gamma
    dx = (inv_std / width) * (
        width * dxhat
        - np.sum(dxhat, axis=-1, keepdims=True)
        - xhat * np.sum(dxhat * xhat, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def rotate_pairs(x: np.ndarray) -> np.ndarray:
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    return np.stack((-odd, even), axis=-1).reshape(x.shape)


def inverse_rotate_pairs(x: np.ndarray) -> np.ndarray:
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    return np.stack((odd, -even), axis=-1).reshape(x.shape)


def rope_tables(positions: np.ndarray, head_dim: int):
    # Matches Leo.py's existing layout: concatenate the angles in two halves,
    # while rotate_pairs rotates adjacent pairs. This deliberately preserves
    # the current PyTorch implementation rather than silently changing it.
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    half_angles = positions[:, None].astype(np.float64) * inv_freq[None, :]
    angles = np.concatenate((half_angles, half_angles), axis=-1)[None, None, :, :]
    return np.cos(angles), np.sin(angles)


def rope_apply(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    return x * cos + rotate_pairs(x) * sin


def rope_backward(grad: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    return grad * cos + inverse_rotate_pairs(grad) * sin


def dropout(x: np.ndarray, probability: float, training: bool, rng: np.random.Generator):
    if not training or probability <= 0.0:
        return x, None
    keep = 1.0 - probability
    mask = (rng.random(x.shape) < keep).astype(x.dtype) / keep
    return x * mask, mask


class LeoNumpy:
    """Manual NumPy Transformer with gradients and AdamW training."""

    def __init__(self, vocab_size: int, config: dict[str, Any], seed: int = 1337):
        self.vocab_size = int(vocab_size)
        self.config = dict(config)
        self.d = int(config["embed_dim"])
        self.h = int(config["nhead"])
        self.layers = int(config["num_layers"])
        self.ff = int(config["ff_dim"])
        self.max_len = int(config["max_len"])
        self.dropout_p = float(config["dropout"])
        if self.d % self.h or (self.d // self.h) % 2:
            raise ValueError("embed_dim must divide evenly into an even RoPE head dimension")
        self.hd = self.d // self.h
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self._initialize()

    def _weight(self, name: str, shape: tuple[int, ...], fan_in: int | None = None):
        # Leo is retrained from scratch. Use a stable fan-in initialization;
        # unlike checkpoint conversion this is not intended to reproduce old weights.
        fan = fan_in or shape[0]
        limit = math.sqrt(6.0 / max(1, fan + shape[-1]))
        self.params[name] = self.rng.uniform(-limit, limit, size=shape).astype(np.float32)

    def _initialize(self):
        self.params["embedding"] = self.rng.normal(0.0, 0.02, (self.vocab_size, self.d)).astype(np.float32)
        for name in ("final_gamma",):
            self.params[name] = np.ones(self.d, dtype=np.float32)
        self.params["final_beta"] = np.zeros(self.d, dtype=np.float32)
        for i in range(self.layers):
            p = f"blocks.{i}."
            self.params[p + "ln1_gamma"] = np.ones(self.d, dtype=np.float32)
            self.params[p + "ln1_beta"] = np.zeros(self.d, dtype=np.float32)
            self.params[p + "ln2_gamma"] = np.ones(self.d, dtype=np.float32)
            self.params[p + "ln2_beta"] = np.zeros(self.d, dtype=np.float32)
            self._weight(p + "qkv_w", (self.d, 3 * self.d))
            self.params[p + "qkv_b"] = np.zeros(3 * self.d, dtype=np.float32)
            self._weight(p + "out_w", (self.d, self.d))
            self.params[p + "out_b"] = np.zeros(self.d, dtype=np.float32)
            self._weight(p + "ff1_w", (self.d, self.ff))
            self.params[p + "ff1_b"] = np.zeros(self.ff, dtype=np.float32)
            self._weight(p + "ff2_w", (self.ff, self.d))
            self.params[p + "ff2_b"] = np.zeros(self.d, dtype=np.float32)

    def _block_forward(self, x, i: int, training: bool):
        p = f"blocks.{i}."
        n1, n1c = layer_norm(x, self.params[p + "ln1_gamma"], self.params[p + "ln1_beta"])
        qkv = linear(n1, self.params[p + "qkv_w"], self.params[p + "qkv_b"])
        b, t, _ = qkv.shape
        qkv = qkv.reshape(b, t, 3, self.h, self.hd).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = rope_tables(np.arange(t), self.hd)
        qr, kr = rope_apply(q, cos, sin), rope_apply(k, cos, sin)
        scores = (qr @ kr.transpose(0, 1, 3, 2)) / math.sqrt(self.hd)
        causal = np.triu(np.ones((t, t), dtype=bool), k=1)
        scores = np.where(causal[None, None, :, :], -1e30, scores)
        probs = softmax(scores, axis=-1)
        context = probs @ v
        merged = context.transpose(0, 2, 1, 3).reshape(b, t, self.d)
        attn_pre = linear(merged, self.params[p + "out_w"], self.params[p + "out_b"])
        attn_out, attn_mask = dropout(attn_pre, self.dropout_p, training, self.rng)
        residual = x + attn_out
        n2, n2c = layer_norm(residual, self.params[p + "ln2_gamma"], self.params[p + "ln2_beta"])
        ff_pre = linear(n2, self.params[p + "ff1_w"], self.params[p + "ff1_b"])
        ff_act = gelu(ff_pre)
        ff2 = linear(ff_act, self.params[p + "ff2_w"], self.params[p + "ff2_b"])
        ff_out, ff_mask = dropout(ff2, self.dropout_p, training, self.rng)
        y = residual + ff_out
        cache = (x, n1c, n1, qkv, q, k, v, qr, kr, cos, sin, probs, context,
                 merged, attn_mask, residual, n2c, n2, ff_pre, ff_act, ff_mask)
        return y, cache

    def forward(self, token_ids: np.ndarray, training: bool = False, return_cache: bool = False):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[1] > self.max_len:
            raise ValueError(f"Expected [batch, sequence] input with sequence <= {self.max_len}")
        x = self.params["embedding"][ids]
        block_caches = []
        for i in range(self.layers):
            x, cache = self._block_forward(x, i, training)
            if return_cache:
                block_caches.append(cache)
        final, final_cache = layer_norm(x, self.params["final_gamma"], self.params["final_beta"])
        logits = final @ self.params["embedding"].T
        if return_cache:
            return logits, (ids, block_caches, final_cache, final)
        return logits

    def loss_and_backward(self, x: np.ndarray, targets: np.ndarray):
        logits, cache = self.forward(x, training=True, return_cache=True)
        ids, block_caches, final_cache, final = cache
        b, t, vocab = logits.shape
        flat = logits.reshape(-1, vocab).astype(np.float64)
        target_flat = targets.reshape(-1).astype(np.int64)
        probs = softmax(flat, axis=-1)
        loss = -np.log(np.maximum(probs[np.arange(len(target_flat)), target_flat], 1e-30)).mean()
        dlogits = probs
        dlogits[np.arange(len(target_flat)), target_flat] -= 1.0
        dlogits /= len(target_flat)
        dlogits = dlogits.reshape(b, t, vocab).astype(np.float32)

        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        grads["embedding"] += dlogits.reshape(-1, vocab).T @ final.reshape(-1, self.d)
        dx = dlogits @ self.params["embedding"]
        dx, grads["final_gamma"], grads["final_beta"] = layer_norm_backward(dx, final_cache)

        for i in reversed(range(self.layers)):
            (x0, n1c, n1, qkv, q, k, v, qr, kr, cos, sin, attn_probs, context,
             merged, attn_mask, residual, n2c, n2, ff_pre, ff_act, ff_mask) = block_caches[i]
            p = f"blocks.{i}."
            # MLP branch and residual
            dff2 = dx if ff_mask is None else dx * ff_mask
            dn2, grads[p + "ff2_w"], grads[p + "ff2_b"] = linear_backward(ff_act, self.params[p + "ff2_w"], dff2)
            dact = dn2 @ self.params[p + "ff2_w"].T
            dpre = gelu_backward(ff_pre, dact)
            dn2, grads[p + "ff1_w"], grads[p + "ff1_b"] = linear_backward(n2, self.params[p + "ff1_w"], dpre)
            dres_ln, grads[p + "ln2_gamma"], grads[p + "ln2_beta"] = layer_norm_backward(dn2, n2c)
            dresidual = dx + dres_ln

            # Attention branch
            dattno = dresidual if attn_mask is None else dresidual * attn_mask
            dmerged, grads[p + "out_w"], grads[p + "out_b"] = linear_backward(merged, self.params[p + "out_w"], dattno)
            dcontext = dmerged.reshape(b, t, self.h, self.hd).transpose(0, 2, 1, 3)
            dp = dcontext @ v.transpose(0, 1, 3, 2)
            dv = attn_probs.transpose(0, 1, 3, 2) @ dcontext
            ds = attn_probs * (dp - np.sum(dp * attn_probs, axis=-1, keepdims=True))
            ds = ds / math.sqrt(self.hd)
            dqr = ds @ kr
            dkr = ds.transpose(0, 1, 3, 2) @ qr
            dq = rope_backward(dqr, cos, sin)
            dk = rope_backward(dkr, cos, sin)
            dqkv = np.stack((dq, dk, dv), axis=2).transpose(1, 3, 2, 0, 4).reshape(b, t, 3 * self.d)
            dn1, grads[p + "qkv_w"], grads[p + "qkv_b"] = linear_backward(n1, self.params[p + "qkv_w"], dqkv)
            dx_attn, grads[p + "ln1_gamma"], grads[p + "ln1_beta"] = layer_norm_backward(dn1, n1c)
            dx = dresidual + dx_attn

        np.add.at(grads["embedding"], ids.reshape(-1), dx.reshape(-1, self.d))
        return float(loss), grads

    @staticmethod
    def grad_norm(grads):
        return math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))

    def clip_gradients(self, grads, max_norm: float):
        norm = self.grad_norm(grads)
        if norm > max_norm:
            scale = max_norm / (norm + 1e-12)
            for g in grads.values():
                g *= scale
        return norm

    def generate(self, tokenizer: Tokenizer, prompt: str, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_k: int = 40, seed: int | None = None):
        if temperature <= 0 or max_new_tokens < 0:
            raise ValueError("temperature must be positive and max_new_tokens non-negative")
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt).ids or [0]
        eos_id = tokenizer.token_to_id("<|eos|>")
        for _ in range(max_new_tokens):
            context = np.asarray([ids[-self.max_len:]], dtype=np.int64)
            scores = self.forward(context, training=False)[0, -1].astype(np.float64) / temperature
            if top_k > 0:
                k = min(top_k, len(scores))
                threshold = np.partition(scores, -k)[-k]
                scores[scores < threshold] = -np.inf
            probs = softmax(scores)
            next_id = int(rng.choice(len(probs), p=probs))
            ids.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break
        return tokenizer.decode(ids, skip_special_tokens=True)

    def save(self, path: Path, optimizer: "AdamW", step: int, best_val: float, args):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "metadata": np.asarray(json.dumps({
                "step": step, "best_val_loss": best_val, "vocab_size": self.vocab_size,
                "config": self.config, "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "seed": args.seed,
            })),
        }
        payload.update({f"param::{k}": v for k, v in self.params.items()})
        payload.update(optimizer.state_arrays())
        np.savez(path, **payload)

    def load(self, path: Path, optimizer: "AdamW"):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
            if int(meta["vocab_size"]) != self.vocab_size or meta["config"] != self.config:
                raise ValueError("Checkpoint model/tokenizer configuration mismatch")
            for name in self.params:
                key = f"param::{name}"
                if key not in data or data[key].shape != self.params[name].shape:
                    raise ValueError(f"Invalid or missing parameter in NumPy checkpoint: {name}")
                self.params[name][...] = data[key]
            optimizer.load_state_arrays(data)
        return int(meta["step"]), float(meta["best_val_loss"])


class AdamW:
    def __init__(self, params: dict[str, np.ndarray], lr: float, weight_decay: float, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.weight_decay = lr, weight_decay
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.step_count = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads):
        self.step_count += 1
        correction1 = 1.0 - self.beta1**self.step_count
        correction2 = 1.0 - self.beta2**self.step_count
        for name, param in self.params.items():
            grad = grads[name]
            self.m[name] *= self.beta1
            self.m[name] += (1.0 - self.beta1) * grad
            self.v[name] *= self.beta2
            self.v[name] += (1.0 - self.beta2) * grad * grad
            mhat = self.m[name] / correction1
            vhat = self.v[name] / correction2
            param *= 1.0 - self.lr * self.weight_decay
            param -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def state_arrays(self):
        out = {"optimizer::step": np.asarray(self.step_count, dtype=np.int64)}
        out.update({f"optimizer::m::{k}": v for k, v in self.m.items()})
        out.update({f"optimizer::v::{k}": v for k, v in self.v.items()})
        return out

    def load_state_arrays(self, data):
        self.step_count = int(data["optimizer::step"].item()) if "optimizer::step" in data else 0
        for name in self.params:
            for prefix, destination in (("m", self.m), ("v", self.v)):
                key = f"optimizer::{prefix}::{name}"
                if key in data:
                    destination[name][...] = data[key]


def train_tokenizer(text: str, path: Path, vocab_size: int):
    if vocab_size < 300:
        raise ValueError("vocab-size must be at least 300 for byte-level BPE")
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.ByteLevel()])
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", "<|eos|>"],
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def get_batch(data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    offsets = np.arange(block_size + 1)
    batch = data[starts[:, None] + offsets[None, :]]
    return batch[:, :-1], batch[:, 1:]


def evaluate(model: LeoNumpy, train_data: np.ndarray, val_data: np.ndarray,
             batch_size: int, block_size: int, batches: int, rng: np.random.Generator):
    losses = []
    for data in (train_data, val_data):
        split_losses = []
        for _ in range(batches):
            x, y = get_batch(data, batch_size, block_size, rng)
            logits = model.forward(x)
            flat = logits.reshape(-1, logits.shape[-1]).astype(np.float64)
            target = y.reshape(-1)
            p = softmax(flat)
            split_losses.append(float(-np.log(np.maximum(p[np.arange(len(target)), target], 1e-30)).mean()))
        losses.append(float(np.mean(split_losses)))
    return losses


def main():
    parser = argparse.ArgumentParser(description="Train Leo's small Transformer language model with NumPy.")
    parser.add_argument("--data", type=Path, required=True, help="UTF-8 corpus file")
    parser.add_argument("--tokenizer", type=Path, default=Path("nanolm_bpe_2k.json"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--prepare-tokenizer", action="store_true")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/leo_numpy_latest.npz"))
    parser.add_argument("--best-checkpoint", type=Path, default=Path("runs/leo_numpy_best.npz"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--prompt", default="To be, or not to be:")
    parser.add_argument("--generate", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-csv", type=Path, default=Path("runs/leo_numpy_training.csv"))
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.block_size < 2:
        parser.error("steps and batch-size must be positive; block-size must be at least 2")
    text = args.data.read_text(encoding="utf-8")
    if args.prepare_tokenizer:
        tokenizer = train_tokenizer(text, args.tokenizer, args.vocab_size)
        ids = tokenizer.encode(text[:2000]).ids
        print(f"Tokenizer saved: {args.tokenizer} | vocabulary: {tokenizer.get_vocab_size():,} | round-trip: {tokenizer.decode(ids) == text[:2000]}")
        return
    if not args.tokenizer.is_file():
        parser.error(f"Tokenizer not found: {args.tokenizer}; create it with --prepare-tokenizer first")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ids = np.asarray(tokenizer.encode(text).ids, dtype=np.int32)
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is not None:
        ids = np.concatenate((ids, np.asarray([eos_id], dtype=np.int32)))
    if len(ids) <= args.block_size + 1:
        parser.error("Tokenized corpus is too short for the selected block size")
    split = int(0.9 * len(ids))
    train_data, val_data = ids[:split], ids[split:]
    if len(val_data) <= args.block_size + 1:
        parser.error("Validation portion is too short for block size")

    config = dict(DEFAULT_CONFIG)
    config["max_len"] = args.block_size
    model = LeoNumpy(tokenizer.get_vocab_size(), config, seed=args.seed)
    optimizer = AdamW(model.params, args.learning_rate, args.weight_decay)
    start_step, best = 0, float("inf")
    if args.resume:
        start_step, best = model.load(args.resume, optimizer)
        print(f"Resumed NumPy checkpoint at step {start_step}: {args.resume}")

    rng = np.random.default_rng(args.seed + start_step)
    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    new_log = not args.log_csv.exists() or start_step == 0
    with args.log_csv.open("a" if not new_log else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(["step", "train_loss", "val_loss", "val_perplexity", "grad_norm", "seconds"])
        started = time.time()
        print(f"Backend: NumPy CPU | tokens: {len(ids):,} | vocab: {tokenizer.get_vocab_size():,} | parameters: {sum(p.size for p in model.params.values()) + model.vocab_size * model.d:,}")
        for step in range(start_step + 1, args.steps + 1):
            x, y = get_batch(train_data, args.batch_size, args.block_size, rng)
            train_loss, grads = model.loss_and_backward(x, y)
            grad_norm = model.clip_gradients(grads, 1.0)
            optimizer.step(grads)
            if step == 1 or step % args.eval_interval == 0 or step == args.steps:
                train_eval, val_loss = evaluate(model, train_data, val_data, args.batch_size,
                                                args.block_size, args.eval_batches, rng)
                elapsed = time.time() - started
                perplexity = math.exp(min(val_loss, 20.0))
                print(f"Step {step}/{args.steps} | train loss {train_eval:.4f} | val loss {val_loss:.4f} | val perplexity {perplexity:.2f} | grad norm {grad_norm:.4f} | {elapsed:.1f}s")
                writer.writerow([step, f"{train_eval:.6f}", f"{val_loss:.6f}", f"{perplexity:.6f}", f"{grad_norm:.6f}", f"{elapsed:.2f}"])
                f.flush()
                if val_loss < best:
                    best = val_loss
                    model.save(args.best_checkpoint, optimizer, step, best, args)
                    print(f"Best checkpoint saved: {args.best_checkpoint}")
            if step % 500 == 0:
                model.save(args.checkpoint, optimizer, step, best, args)
        model.save(args.checkpoint, optimizer, args.steps, best, args)
    print(f"Latest checkpoint saved: {args.checkpoint}")
    print(model.generate(tokenizer, args.prompt, args.generate, args.temperature, args.top_k, args.seed))


if __name__ == "__main__":
    main()
