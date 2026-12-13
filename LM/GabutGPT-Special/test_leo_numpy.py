import sys

import numpy as np

from Leo_numpy import LeoNumpy, rope_apply, rope_tables


def check_rope_relative_position():
    """Skor q.k harus hanya bergantung pada jarak relatif, bukan posisi absolut."""
    cos, sin = rope_tables(32, 8)
    rng = np.random.default_rng(1)
    q, k = rng.standard_normal(8), rng.standard_normal(8)

    def score(m, n):
        qm = rope_apply(q[None, None, None, :] * np.ones((1, 1, 32, 1)), cos, sin)[0, 0, m]
        kn = rope_apply(k[None, None, None, :] * np.ones((1, 1, 32, 1)), cos, sin)[0, 0, n]
        return float(qm @ kn)

    diffs = [abs(score(m + d, m) - score(d, 0)) for d in (1, 2, 5) for m in (1, 7, 20)]
    worst = max(diffs)
    print(f"RoPE posisi relatif   : selisih terbesar {worst:.2e}  ->  {'ok' if worst < 1e-9 else 'GAGAL'}")
    return worst < 1e-9


def check_gradients():
    """Gradien analitik (backward manual) harus sama dengan gradien numerik (selisih hingga)."""
    config = dict(embed_dim=16, nhead=2, num_layers=2, ff_dim=32, max_len=8, dropout=0.0)
    model = LeoNumpy(40, config, seed=3)
    for name in model.params:
        model.params[name] = model.params[name].astype(np.float64)
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 40, (3, 8)), rng.integers(0, 40, (3, 8))
    _, grads = model.loss_and_backward(x, y)

    bad = {}
    for name, grad in grads.items():
        param = model.params[name]
        for flat in rng.choice(param.size, size=min(5, param.size), replace=False):
            idx = np.unravel_index(flat, param.shape)
            old, eps = param[idx], 1e-6
            param[idx] = old + eps
            hi, _ = model.loss_and_backward(x, y)
            param[idx] = old - eps
            lo, _ = model.loss_and_backward(x, y)
            param[idx] = old
            numeric, analytic = (hi - lo) / (2 * eps), grad[idx]
            if abs(numeric - analytic) > 1e-5 + 1e-3 * max(abs(numeric), abs(analytic)):
                bad[name] = max(bad.get(name, 0.0), abs(numeric - analytic))
    print(f"Gradien vs numerik    : {len(bad)} parameter bermasalah  ->  {'ok' if not bad else 'GAGAL'}")
    for name, err in sorted(bad.items()):
        print(f"    {name}: selisih {err:.2e}")
    return not bad


if __name__ == "__main__":
    results = [check_rope_relative_position(), check_gradients()]
    print("\nSEMUA UJI LOLOS" if all(results) else "\nADA UJI GAGAL")
    sys.exit(0 if all(results) else 1)
