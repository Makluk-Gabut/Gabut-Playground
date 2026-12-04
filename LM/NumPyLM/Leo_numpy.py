"""Leo NumPy Edition: fresh NumPy training for a small decoder Transformer."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError as exc:
    raise SystemExit("Install dependencies: python -m pip install -r requirements.txt") from exc


DEFAULT_CONFIG = {
    "embed_dim": 128,
    "nhead": 4,
    "num_layers": 10,
    "ff_dim": 512,
    "max_len": 128,
    "dropout": 0.1,
}


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x):
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def gelu_grad(x, grad):
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x**2)
    derivative = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du
    return grad * derivative


def linear_backward(x, w, grad):
    flat_grad = grad.reshape(-1, grad.shape[-1])
    dx = flat_grad @ w.T
    dw = x.reshape(-1, x.shape[-1]).T @ flat_grad
    db = flat_grad.sum(axis=0)
    return dx.reshape(*grad.shape[:-1], w.shape[0]), dw, db


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    inv = 1.0 / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + eps)
    xhat = centered * inv
    return xhat * gamma + beta, (xhat, inv, gamma)


def layer_norm_backward(grad, cache):
    xhat, inv, gamma = cache
    width = grad.shape[-1]
    axes = tuple(range(grad.ndim - 1))
    dgamma = np.sum(grad * xhat, axis=axes)
    dbeta = np.sum(grad, axis=axes)
    dxhat = grad * gamma
    dx = (inv / width) * (
        width * dxhat
        - dxhat.sum(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def rotate_pairs(x):
    pair = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return np.stack((-pair[..., 1], pair[..., 0]), axis=-1).reshape(x.shape)


def inverse_rotate_pairs(x):
    pair = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return np.stack((pair[..., 1], -pair[..., 0]), axis=-1).reshape(x.shape)


def rope_tables(seq_len, head_dim):
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    half = np.arange(seq_len, dtype=np.float64)[:, None] * inv_freq[None, :]
    angles = np.concatenate((half, half), axis=-1)[None, None, :, :]
    return np.cos(angles), np.sin(angles)


def rope_apply(x, cos, sin):
    return x * cos + rotate_pairs(x) * sin


def rope_backward(grad, cos, sin):
    # Inverse of y = x*cos + R(x)*sin is y*cos + R^-1(y)*sin.
    # For the adjacent-pair convention used here, R(x) = [-x1, x0].
    # R^-1(g) = [g1, -g0] = inverse_rotate_pairs(g).
    return grad * cos + inverse_rotate_pairs(grad) * sin


def apply_dropout(x, probability, training, rng):
    if not training or probability <= 0:
        return x, None
    keep = 1.0 - probability
    mask = (rng.random(x.shape) < keep).astype(x.dtype) / keep
    return x * mask, mask


class LeoNumpy:
    def __init__(self, vocab_size, config=None, seed=1337):
        self.config = dict(DEFAULT_CONFIG if config is None else config)
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(self.config["embed_dim"])
        self.n_head = int(self.config["nhead"])
        self.num_layers = int(self.config["num_layers"])
        self.ff_dim = int(self.config["ff_dim"])
        self.max_len = int(self.config["max_len"])
        self.dropout = float(self.config["dropout"])
        if self.embed_dim % self.n_head:
            raise ValueError("embed_dim must be divisible by nhead")
        self.head_dim = self.embed_dim // self.n_head
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.rng = np.random.default_rng(seed)
        self.params = {}
        self._initialize(seed)

    def _init_weight(self, name, fan_in, fan_out):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        self.params[name] = self.rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)

    def _initialize(self, seed):
        del seed
        self.params["embedding"] = self.rng.normal(0.0, 0.02, (self.vocab_size, self.embed_dim)).astype(np.float32)
        self.params["final_gamma"] = np.ones(self.embed_dim, dtype=np.float32)
        self.params["final_beta"] = np.zeros(self.embed_dim, dtype=np.float32)
        for i in range(self.num_layers):
            p = f"blocks.{i}."
            self.params[p + "ln1_gamma"] = np.ones(self.embed_dim, dtype=np.float32)
            self.params[p + "ln1_beta"] = np.zeros(self.embed_dim, dtype=np.float32)
            self.params[p + "ln2_gamma"] = np.ones(self.embed_dim, dtype=np.float32)
            self.params[p + "ln2_beta"] = np.zeros(self.embed_dim, dtype=np.float32)
            self._init_weight(p + "qkv_w", self.embed_dim, 3 * self.embed_dim)
            self.params[p + "qkv_b"] = np.zeros(3 * self.embed_dim, dtype=np.float32)
            self._init_weight(p + "out_w", self.embed_dim, self.embed_dim)
            self.params[p + "out_b"] = np.zeros(self.embed_dim, dtype=np.float32)
            self._init_weight(p + "ff1_w", self.embed_dim, self.ff_dim)
            self.params[p + "ff1_b"] = np.zeros(self.ff_dim, dtype=np.float32)
            self._init_weight(p + "ff2_w", self.ff_dim, self.embed_dim)
            self.params[p + "ff2_b"] = np.zeros(self.embed_dim, dtype=np.float32)

    def _block(self, x, index, training):
        p = f"blocks.{index}."
        n1, n1_cache = layer_norm(x, self.params[p + "ln1_gamma"], self.params[p + "ln1_beta"])
        batch, seq, _ = n1.shape

        qkv = n1 @ self.params[p + "qkv_w"] + self.params[p + "qkv_b"]
        qkv = qkv.reshape(batch, seq, 3, self.n_head, self.head_dim)
        qkv = qkv.transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        cos, sin = rope_tables(seq, self.head_dim)
        qr, kr = rope_apply(q, cos, sin), rope_apply(k, cos, sin)
        scores = (qr @ kr.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores = np.where(causal[None, None, :, :], -1e30, scores)
        probs = softmax(scores, axis=-1)
        context = probs @ v

        merged = context.transpose(0, 2, 1, 3).reshape(batch, seq, self.embed_dim)
        attn_pre = merged @ self.params[p + "out_w"] + self.params[p + "out_b"]
        attn, attn_mask = apply_dropout(attn_pre, self.dropout, training, self.rng)
        residual = x + attn

        n2, n2_cache = layer_norm(residual, self.params[p + "ln2_gamma"], self.params[p + "ln2_beta"])
        ff_pre = n2 @ self.params[p + "ff1_w"] + self.params[p + "ff1_b"]
        ff_act = gelu(ff_pre)
        ff_pre2 = ff_act @ self.params[p + "ff2_w"] + self.params[p + "ff2_b"]
        ff_out, ff_mask = apply_dropout(ff_pre2, self.dropout, training, self.rng)

        cache = (n1, n1_cache, q, k, v, qr, kr, cos, sin, probs,
                 merged, attn_mask, n2, n2_cache, ff_pre, ff_act, ff_mask)
        return residual + ff_out, cache

    def forward(self, token_ids, training=False, return_cache=False):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[1] > self.max_len:
            raise ValueError("Input must be [batch, time] with time <= max_len")

        x = self.params["embedding"][ids]
        caches = []
        for i in range(self.num_layers):
            x, cache = self._block(x, i, training)
            if return_cache:
                caches.append(cache)

        final, final_cache = layer_norm(x, self.params["final_gamma"], self.params["final_beta"])
        logits = final @ self.params["embedding"].T
        if return_cache:
            return logits, (ids, caches, final_cache, final)
        return logits

    def loss_and_backward(self, token_ids, targets):
        logits, (ids, caches, final_cache, final) = self.forward(token_ids, training=True, return_cache=True)
        batch, seq, vocab = logits.shape
        target = targets.reshape(-1).astype(np.int64)

        flat_logits = logits.reshape(-1, vocab).astype(np.float64)
        probs = softmax(flat_logits, axis=-1)
        loss = -np.log(np.maximum(probs[np.arange(target.size), target], 1e-30)).mean()

        d_logits = probs
        d_logits[np.arange(target.size), target] -= 1.0
        d_logits /= target.size
        d_logits = d_logits.reshape(batch, seq, vocab).astype(np.float32)

        grads = {name: np.zeros_like(value) for name, value in self.params.items()}

        # Tied input/output embedding: output head and embedding receive the same gradient.
        grads["embedding"] += d_logits.reshape(-1, vocab).T @ final.reshape(-1, self.embed_dim)
        dx = d_logits @ self.params["embedding"]
        dx, grads["final_gamma"], grads["final_beta"] = layer_norm_backward(dx, final_cache)

        for i in reversed(range(self.num_layers)):
            (n1, n1_cache, q, k, v, qr, kr, cos, sin, probs_attn,
             merged, attn_mask, n2, n2_cache, ff_pre, ff_act, ff_mask) = caches[i]
            del q, k
            p = f"blocks.{i}."

            # SwiGLU MLP branch.
            d_ff_out = dx if ff_mask is None else dx * ff_mask
            d_ff_act, grads[p + "ff2_w"], grads[p + "ff2_b"] = linear_backward(
                ff_act, self.params[p + "ff2_w"], d_ff_out
            )
            d_ff_pre = gelu_grad(ff_pre, d_ff_act)
            d_n2, grads[p + "ff1_w"], grads[p + "ff1_b"] = linear_backward(
                n2, self.params[p + "ff1_w"], d_ff_pre
            )
            d_residual_ln, grads[p + "ln2_gamma"], grads[p + "ln2_beta"] = layer_norm_backward(d_n2, n2_cache)
            d_residual = dx + d_residual_ln

            # Attention output branch.
            d_attn = d_residual if attn_mask is None else d_residual * attn_mask
            d_merged, grads[p + "out_w"], grads[p + "out_b"] = linear_backward(
                merged, self.params[p + "out_w"], d_attn
            )

            d_context = d_merged.reshape(batch, seq, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
            d_probs = d_context @ v.transpose(0, 1, 3, 2)
            d_v = probs_attn.transpose(0, 1, 3, 2) @ d_context
            d_scores = probs_attn * (
                d_probs - np.sum(d_probs * probs_attn, axis=-1, keepdims=True)
            ) / math.sqrt(self.head_dim)

            d_qr = d_scores @ kr
            d_kr = d_scores.transpose(0, 1, 3, 2) @ qr
            d_q = rope_backward(d_qr, cos, sin)
            d_k = rope_backward(d_kr, cos, sin)

            # Repack [B,H,T,D] back to [B,T,3,H,D] row layout.
            dq = d_q.transpose(0, 2, 1, 3).reshape(batch, seq, self.embed_dim)
            dk = d_k.transpose(0, 2, 1, 3).reshape(batch, seq, self.embed_dim)
            dv = d_v.transpose(0, 2, 1, 3).reshape(batch, seq, self.embed_dim)
            d_qkv = np.concatenate((dq, dk, dv), axis=-1)

            d_n1, grads[p + "qkv_w"], grads[p + "qkv_b"] = linear_backward(
                n1, self.params[p + "qkv_w"], d_qkv
            )
            d_attn_ln, grads[p + "ln1_gamma"], grads[p + "ln1_beta"] = layer_norm_backward(d_n1, n1_cache)

            # Residual path plus attention branch, then continue toward earlier layers.
            dx = d_residual + d_attn_ln

        # Input embedding gradient from every token position.
        np.add.at(grads["embedding"], ids.reshape(-1), dx.reshape(-1, self.embed_dim))
        return float(loss), grads

    def save(self, path, optimizer, step, best_loss):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "step": int(step),
            "best_val_loss": float(best_loss),
            "vocab_size": self.vocab_size,
            "config": self.config,
            "optimizer_step": int(optimizer.step_count),
        }
        payload = {"metadata": np.asarray(json.dumps(metadata))}
        payload.update({"param::" + name: value for name, value in self.params.items()})
        payload.update({"m::" + name: value for name, value in optimizer.m.items()})
        payload.update({"v::" + name: value for name, value in optimizer.v.items()})
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **payload)
        tmp.replace(path)

    def load(self, path, optimizer):
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata["vocab_size"] != self.vocab_size or metadata["config"] != self.config:
                raise ValueError("Checkpoint configuration or tokenizer vocabulary mismatch")
            for name, value in self.params.items():
                key = "param::" + name
                if key not in data:
                    raise ValueError(f"Missing parameter in checkpoint: {name}")
                value[...] = data[key]
            for name in optimizer.m:
                optimizer.m[name][...] = data["m::" + name]
                optimizer.v[name][...] = data["v::" + name]
            optimizer.step_count = int(metadata["optimizer_step"])
        return int(metadata["step"]), float(metadata["best_val_loss"])

    def generate(self, tokenizer, prompt, max_new_tokens=120, temperature=0.8, top_k=40, seed=None):
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt).ids or [0]
        eos = tokenizer.token_to_id("<|eos|>")
        for _ in range(max_new_tokens):
            context = np.asarray([ids[-self.max_len:]], dtype=np.int64)
            scores = self.forward(context)[0, -1].astype(np.float64) / temperature
            if top_k > 0:
                k = min(top_k, scores.size)
                threshold = np.partition(scores, -k)[-k]
                scores[scores < threshold] = -np.inf
            next_id = int(rng.choice(scores.size, p=softmax(scores)))
            ids.append(next_id)
            if eos is not None and next_id == eos:
                break
        return tokenizer.decode(ids, skip_special_tokens=True)


class AdamW:
    def __init__(self, params, learning_rate, weight_decay, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, grads):
        self.step_count += 1
        c1 = 1.0 - self.beta1**self.step_count
        c2 = 1.0 - self.beta2**self.step_count
        for name, param in self.params.items():
            grad = grads[name]
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * grad * grad
            if param.ndim >= 2:
                param *= 1.0 - self.learning_rate * self.weight_decay
            param -= self.learning_rate * (self.m[name] / c1) / (np.sqrt(self.v[name] / c2) + self.eps)


def train_tokenizer(text, path, vocab_size):
    if vocab_size < 300:
        raise ValueError("vocab-size must be at least 300")
    tok = Tokenizer(models.BPE(unk_token="[UNK]", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.ByteLevel()])
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", "<|eos|>"],
    )
    tok.train_from_iterator([text], trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return tok


def get_batch(data, batch_size, block_size, rng):
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    indexes = starts[:, None] + np.arange(block_size + 1)[None, :]
    batch = data[indexes]
    return batch[:, :-1], batch[:, 1:]


def evaluate(model, data, batch_size, block_size, batches, rng):
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, batch_size, block_size, rng)
        logits = model.forward(x).reshape(-1, model.vocab_size).astype(np.float64)
        probs = softmax(logits, axis=-1)
        target = y.reshape(-1)
        losses.append(float(-np.log(np.maximum(probs[np.arange(target.size), target], 1e-30)).mean()))
    return float(np.mean(losses))


def grad_norm(grads):
    return math.sqrt(sum(float(np.sum(value.astype(np.float64) ** 2)) for value in grads.values()))


def main():
    parser = argparse.ArgumentParser(description="Train Leo from scratch using NumPy")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("nanolm_bpe_2k.json"))
    parser.add_argument("--prepare-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    text = args.data.read_text(encoding="utf-8")
    if args.prepare_tokenizer:
        tok = train_tokenizer(text, args.tokenizer, args.vocab_size)
        print(f"Tokenizer saved: {args.tokenizer} | vocab={tok.get_vocab_size():,}")
        return

    if not args.tokenizer.is_file():
        parser.error(f"Tokenizer not found: {args.tokenizer}; use --prepare-tokenizer")

    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = np.asarray(tok.encode(text).ids, dtype=np.int32)
    eos = tok.token_to_id("<|eos|>")
    if eos is not None:
        ids = np.append(ids, eos)
    if len(ids) <= args.block_size + 1:
        parser.error("Corpus too short for block-size")

    split = int(0.9 * len(ids))
    train, val = ids[:split], ids[split:]
    if len(val) <= args.block_size + 1:
        parser.error("Validation split too short for block-size")

    config = dict(DEFAULT_CONFIG, max_len=args.block_size)
    model = LeoNumpy(tok.get_vocab_size(), config, args.seed)
    optimizer = AdamW(model.params, args.learning_rate, args.weight_decay)

    start, best_loss = 0, float("inf")
    if args.resume:
        start, best_loss = model.load(args.resume, optimizer)

    rng = np.random.default_rng(args.seed + start)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "leo_numpy_training.csv"
    write_header = not log_path.exists() or start == 0

    with log_path.open("w" if write_header else "a", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        if write_header:
            writer.writerow(["step", "train_loss", "val_loss", "val_perplexity", "grad_norm", "elapsed_seconds"])
        started = time.time()
        print(f"NumPy CPU | tokens={len(ids):,} | vocab={tok.get_vocab_size():,}")

        for step in range(start + 1, args.steps + 1):
            x, y = get_batch(train, args.batch_size, args.block_size, rng)
            _, grads = model.loss_and_backward(x, y)

            norm = grad_norm(grads)
            if norm > 1.0:
                scale = 1.0 / (norm + 1e-12)
                for grad in grads.values():
                    grad *= scale

            optimizer.step(grads)

            if step == 1 or step % args.eval_interval == 0 or step == args.steps:
                train_loss = evaluate(model, train, args.batch_size, args.block_size, args.eval_batches, rng)
                val_loss = evaluate(model, val, args.batch_size, args.block_size, args.eval_batches, rng)
                elapsed = time.time() - started
                perplexity = math.exp(min(val_loss, 20.0))
                print(f"step {step}/{args.steps} | train={train_loss:.4f} | val={val_loss:.4f} | ppl={perplexity:.2f} | grad={norm:.3f}")
                writer.writerow([step, train_loss, val_loss, perplexity, norm, elapsed])
                log.flush()

                if val_loss < best_loss:
                    best_loss = val_loss
                    model.save(args.output_dir / "leo_numpy_best.npz", optimizer, step, best_loss)

            if step % 500 == 0:
                model.save(args.output_dir / "leo_numpy_latest.npz", optimizer, step, best_loss)

        model.save(args.output_dir / "leo_numpy_latest.npz", optimizer, args.steps, best_loss)


if __name__ == "__main__":
    main()
