from matrix import zeros, shape
from network import sqrt


def init_adam(params):
    m = []
    v = []
    for P in params:
        r, c = shape(P)
        m.append(zeros(r, c))
        v.append(zeros(r, c))
    return {"m": m, "v": v, "t": 0}


def adam_update(params, grads, state,
                lr=0.001, beta1=0.9, beta2=0.999, eps=0.00000001):
    # parameter diubah langsung (in-place)
    state["t"] += 1
    t = state["t"]
    koreksi1 = 1.0 - beta1 ** t
    koreksi2 = 1.0 - beta2 ** t
    for k in range(len(params)):
        P = params[k]
        G = grads[k]
        M = state["m"][k]
        V = state["v"][k]
        for i in range(len(P)):
            baris_P = P[i]
            baris_G = G[i]
            baris_M = M[i]
            baris_V = V[i]
            for j in range(len(baris_P)):
                g = baris_G[j]
                m = beta1 * baris_M[j] + (1.0 - beta1) * g
                v = beta2 * baris_V[j] + (1.0 - beta2) * g * g
                baris_M[j] = m
                baris_V[j] = v
                m_hat = m / koreksi1
                v_hat = v / koreksi2
                baris_P[j] -= lr * m_hat / (sqrt(v_hat) + eps)


if __name__ == "__main__":
    from network import init_network, forward, backward, seed
    from loss import categorical_cross_entropy

    def dekat(x, y, tol=1e-9):
        return abs(x - y) <= tol

    P = [[[1.0]]]
    st = init_adam(P)
    adam_update(P, [[[0.5]]], st)
    assert dekat(P[0][0][0], 0.999)
    assert dekat(st["m"][0][0][0], 0.05)
    assert dekat(st["v"][0][0][0], 0.00025)
    assert st["t"] == 1

    P = [[[1.0]]]
    st = init_adam(P)
    adam_update(P, [[[-300.0]]], st)
    assert dekat(P[0][0][0], 1.001)

    P = [[[1.0]]]
    st = init_adam(P)
    adam_update(P, [[[0.5]]], st)
    adam_update(P, [[[0.5]]], st)
    assert dekat(P[0][0][0], 0.998, 1e-8)
    assert st["t"] == 2

    P = [[[2.0, -3.0]]]
    st = init_adam(P)
    adam_update(P, [[[0.0, 0.0]]], st)
    assert P == [[[2.0, -3.0]]]

    P = [[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0]]]
    st = init_adam(P)
    assert shape(st["m"][0]) == (2, 2) and shape(st["v"][1]) == (1, 2)
    adam_update(P, [[[1.0, -1.0], [1.0, -1.0]], [[2.0, -2.0]]], st)
    assert dekat(P[0][0][0], 0.999) and dekat(P[0][0][1], 2.001)
    assert dekat(P[1][0][0], -0.001) and dekat(P[1][0][1], 0.001)

    P = [[[5.0]]]
    st = init_adam(P)
    for _ in range(300):
        adam_update(P, [[[2.0 * P[0][0][0]]]], st, lr=0.1)
    assert abs(P[0][0][0]) < 0.5

    seed(5)
    w, b = init_network([3, 4, 3])
    X = [[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]]
    Y = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    probs, _ = forward(X, w, b)
    loss_awal = categorical_cross_entropy(Y, probs)
    params = w + b
    st = init_adam(params)
    for _ in range(50):
        probs, cache = forward(X, w, b)
        gW, gb = backward(Y, w, cache)
        adam_update(params, gW + gb, st, lr=0.05)
    probs, _ = forward(X, w, b)
    loss_akhir = categorical_cross_entropy(Y, probs)
    assert loss_akhir < loss_awal

    print("adam lulus")
