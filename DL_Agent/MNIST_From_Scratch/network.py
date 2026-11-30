from matrix import (zeros, shape, matmul, add_bias, transpose,
                    subtract, multiply, scalar_mul, sum_axis0)
from activation import relu, relu_derivative, softmax
from loss import categorical_cross_entropy

_state = [42]


def seed(s):
    _state[0] = s % 4294967296


def uniform():
    _state[0] = (1664525 * _state[0] + 1013904223) % 4294967296
    return _state[0] / 4294967296.0


def randn():
    total = 0.0
    for _ in range(12):
        total += uniform()
    return total - 6.0


def sqrt(x):
    if x < 0.0:
        raise ValueError("sqrt: x tidak boleh negatif")
    if x == 0.0:
        return 0.0
    g = 1.0
    for _ in range(60):
        g = 0.5 * (g + x / g)
    return g


def he_init(fan_in, fan_out, gain=2.0):
    std = sqrt(gain / fan_in)
    return [[randn() * std for _ in range(fan_out)] for _ in range(fan_in)]


def init_bias(fan_out):
    return zeros(1, fan_out)


def init_network(layer_sizes):
    # layer terakhir (softmax) memakai gain 1, layer lain He (gain 2)
    weights = []
    biases = []
    jumlah_layer = len(layer_sizes) - 1
    for i in range(jumlah_layer):
        gain = 1.0 if i == jumlah_layer - 1 else 2.0
        weights.append(he_init(layer_sizes[i], layer_sizes[i + 1], gain))
        biases.append(init_bias(layer_sizes[i + 1]))
    return weights, biases


def forward(X, weights, biases):
    daftar_A = [X]
    daftar_Z = []
    A = X
    jumlah_layer = len(weights)
    for l in range(jumlah_layer):
        Z = add_bias(matmul(A, weights[l]), biases[l])
        daftar_Z.append(Z)
        if l == jumlah_layer - 1:
            A = softmax(Z)
        else:
            A = relu(Z)
        daftar_A.append(A)
    return A, {"A": daftar_A, "Z": daftar_Z}


def backward(Y, weights, cache):
    N = len(Y)
    jumlah_layer = len(weights)
    grad_W = [None] * jumlah_layer
    grad_b = [None] * jumlah_layer

    dZ = subtract(cache["A"][-1], Y)

    for l in range(jumlah_layer - 1, -1, -1):
        A_prev = cache["A"][l]
        grad_W[l] = scalar_mul(matmul(transpose(A_prev), dZ), 1.0 / N)
        grad_b[l] = scalar_mul(sum_axis0(dZ), 1.0 / N)
        if l > 0:
            dA = matmul(dZ, transpose(weights[l]))
            dZ = multiply(dA, relu_derivative(cache["Z"][l - 1]))
    return grad_W, grad_b


if __name__ == "__main__":

    def dekat(x, y, tol=1e-9):
        return abs(x - y) <= tol

    def statistik(m):
        nilai = [x for baris in m for x in baris]
        n = len(nilai)
        rata = sum(nilai) / n
        var = sum((x - rata) * (x - rata) for x in nilai) / n
        return rata, sqrt(var)

    assert sqrt(0.0) == 0.0
    assert dekat(sqrt(4.0), 2.0)
    assert dekat(sqrt(2.0), 1.4142135623730951)
    assert dekat(sqrt(0.000001), 0.001)
    assert dekat(sqrt(2.0 / 784), 0.05050762722761054)

    seed(1)
    total = 0.0
    for _ in range(5000):
        u = uniform()
        assert 0.0 <= u < 1.0
        total += u
    assert abs(total / 5000 - 0.5) < 0.02

    seed(7)
    a = [uniform() for _ in range(5)]
    seed(7)
    b = [uniform() for _ in range(5)]
    assert a == b

    seed(3)
    sampel = [[randn() for _ in range(20000)]]
    rata, std = statistik(sampel)
    assert abs(rata) < 0.05
    assert abs(std - 1.0) < 0.05

    seed(5)
    W = he_init(784, 128)
    assert shape(W) == (784, 128)
    rata, std = statistik(W)
    harapan = sqrt(2.0 / 784)
    assert abs(rata) < 0.005
    assert abs(std - harapan) < 0.1 * harapan

    bias = init_bias(128)
    assert shape(bias) == (1, 128)
    assert sum(bias[0]) == 0.0

    seed(11)
    weights, biases = init_network([784, 128, 64, 10])
    assert len(weights) == 3 and len(biases) == 3
    assert shape(weights[0]) == (784, 128)
    assert shape(weights[1]) == (128, 64)
    assert shape(weights[2]) == (64, 10)
    assert shape(biases[0]) == (1, 128)
    assert shape(biases[1]) == (1, 64)
    assert shape(biases[2]) == (1, 10)
    rata, std = statistik(weights[2])
    assert abs(std - 0.125) < 0.15 * 0.125

    print("init lulus")

    X = [[1.0, 2.0]]
    W1 = [[1.0, -1.0], [0.5, 2.0]]
    b1 = [[0.0, 0.5]]
    W2 = [[1.0, 2.0], [-1.0, 0.5]]
    b2 = [[0.0, 0.0]]
    probs, cache = forward(X, [W1, W2], [b1, b2])
    assert cache["Z"][0] == [[2.0, 3.5]]
    assert cache["A"][1] == [[2.0, 3.5]]
    assert cache["Z"][1] == [[-1.5, 5.75]]
    assert dekat(sum(probs[0]), 1.0, 1e-12)
    assert probs[0][1] > 0.999 and probs[0][0] < 0.001

    W1n = [[1.0, -1.0], [0.5, -2.0]]
    probs, cache = forward(X, [W1n, W2], [b1, b2])
    assert cache["Z"][0] == [[2.0, -4.5]]
    assert cache["A"][1] == [[2.0, 0.0]]

    seed(21)
    weights, biases = init_network([784, 128, 64, 10])
    X = [[uniform() for _ in range(784)] for _ in range(32)]
    probs, cache = forward(X, weights, biases)
    assert shape(probs) == (32, 10)
    assert shape(cache["Z"][0]) == (32, 128)
    assert shape(cache["A"][2]) == (32, 64)
    assert len(cache["A"]) == 4 and len(cache["Z"]) == 3
    for baris in probs:
        assert dekat(sum(baris), 1.0, 1e-9)
        for p in baris:
            assert 0.0 < p < 1.0

    print("forward lulus")

    probs1, cache1 = forward([[1.0, 2.0]], [[[0.0, 0.0], [0.0, 0.0]]], [[[0.0, 0.0]]])
    gW, gb = backward([[1.0, 0.0]], [[[0.0, 0.0], [0.0, 0.0]]], cache1)
    assert dekat(gW[0][0][0], -0.5) and dekat(gW[0][0][1], 0.5)
    assert dekat(gW[0][1][0], -1.0) and dekat(gW[0][1][1], 1.0)
    assert dekat(gb[0][0][0], -0.5) and dekat(gb[0][0][1], 0.5)

    # gradient check: bandingkan dengan turunan numerik
    seed(5)
    w_k, b_k = init_network([3, 4, 3])
    Xk = [[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]]
    Yk = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

    def loss_k():
        p, _ = forward(Xk, w_k, b_k)
        return categorical_cross_entropy(Yk, p)

    _, c_k = forward(Xk, w_k, b_k)
    gW_k, gb_k = backward(Yk, w_k, c_k)
    h = 1e-5
    for l in range(len(w_k)):
        for i in range(len(w_k[l])):
            for j in range(len(w_k[l][0])):
                asli = w_k[l][i][j]
                w_k[l][i][j] = asli + h
                naik = loss_k()
                w_k[l][i][j] = asli - h
                turun = loss_k()
                w_k[l][i][j] = asli
                numerik = (naik - turun) / (2.0 * h)
                assert abs(numerik - gW_k[l][i][j]) < 1e-6
        for j in range(len(b_k[l][0])):
            asli = b_k[l][0][j]
            b_k[l][0][j] = asli + h
            naik = loss_k()
            b_k[l][0][j] = asli - h
            turun = loss_k()
            b_k[l][0][j] = asli
            numerik = (naik - turun) / (2.0 * h)
            assert abs(numerik - gb_k[l][0][j]) < 1e-6

    Y = [[1.0 if j == i % 10 else 0.0 for j in range(10)] for i in range(32)]
    gW, gb = backward(Y, weights, cache)
    assert shape(gW[0]) == (784, 128)
    assert shape(gW[1]) == (128, 64)
    assert shape(gW[2]) == (64, 10)
    assert shape(gb[0]) == (1, 128)
    assert shape(gb[1]) == (1, 64)
    assert shape(gb[2]) == (1, 10)
    assert abs(sum(gb[2][0])) < 1e-9

    print("backprop lulus")
