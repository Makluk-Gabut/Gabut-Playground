def zeros(rows, cols):
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def ones(rows, cols):
    return [[1.0 for _ in range(cols)] for _ in range(rows)]


def shape(a):
    return (len(a), len(a[0]))


def transpose(a):
    rows, cols = shape(a)
    return [[a[i][j] for i in range(rows)] for j in range(cols)]


def add(a, b):
    if shape(a) != shape(b):
        raise ValueError("add: ukuran berbeda " + str(shape(a)) + " vs " + str(shape(b)))
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def subtract(a, b):
    if shape(a) != shape(b):
        raise ValueError("subtract: ukuran berbeda " + str(shape(a)) + " vs " + str(shape(b)))
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def multiply(a, b):
    if shape(a) != shape(b):
        raise ValueError("multiply: ukuran berbeda " + str(shape(a)) + " vs " + str(shape(b)))
    return [[a[i][j] * b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def scalar_mul(a, s):
    return [[x * s for x in row] for row in a]


def matmul(a, b):
    m, n = shape(a)
    n2, p = shape(b)
    if n != n2:
        raise ValueError("matmul: " + str(shape(a)) + " tidak cocok dengan " + str(shape(b)))
    result = zeros(m, p)
    # urutan i-k-j lebih cepat di Python
    for i in range(m):
        row_a = a[i]
        row_r = result[i]
        for k in range(n):
            a_ik = row_a[k]
            row_b = b[k]
            for j in range(p):
                row_r[j] += a_ik * row_b[j]
    return result


def add_bias(a, bias):
    rows, cols = shape(a)
    if shape(bias) != (1, cols):
        raise ValueError("add_bias: bias harus berukuran (1, " + str(cols) + ")")
    b = bias[0]
    return [[a[i][j] + b[j] for j in range(cols)] for i in range(rows)]


def sum_all(a):
    total = 0.0
    for row in a:
        for x in row:
            total += x
    return total


def sum_axis0(a):
    rows, cols = shape(a)
    result = [0.0 for _ in range(cols)]
    for i in range(rows):
        row = a[i]
        for j in range(cols):
            result[j] += row[j]
    return [result]


def mean(a):
    rows, cols = shape(a)
    return sum_all(a) / (rows * cols)


def map_matrix(a, fn):
    return [[fn(x) for x in row] for row in a]


def tes_lanjutan():
    def harus_error(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return True
        return False

    A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    B = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    assert harus_error(add, A, B)
    assert harus_error(subtract, A, B)
    assert harus_error(multiply, A, B)
    assert harus_error(matmul, A, A)
    assert harus_error(add_bias, A, [[1.0, 2.0]])

    I3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert matmul(A, I3) == A
    assert transpose(transpose(A)) == A
    assert transpose(matmul(A, B)) == matmul(transpose(B), transpose(A))

    assert shape(transpose([[1.0, 2.0, 3.0, 4.0]])) == (4, 1)
    assert shape(matmul(zeros(5, 3), zeros(3, 7))) == (5, 7)

    X = scalar_mul(ones(32, 784), 0.5)
    W = scalar_mul(ones(784, 128), 2.0)
    Z = matmul(X, W)
    assert shape(Z) == (32, 128)
    assert Z[0][0] == 784.0 and Z[31][127] == 784.0

    Zr = zeros(2, 2)
    Zr[0][0] = 5.0
    assert Zr[1][0] == 0.0

    salinan = [row[:] for row in A]
    add(A, A)
    scalar_mul(A, 3.0)
    transpose(A)
    add_bias(A, [[1.0, 1.0, 1.0]])
    assert A == salinan

    print("Semua tes lanjutan lulus")


if __name__ == "__main__":
    A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    B = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    assert shape(A) == (2, 3)
    assert zeros(2, 2) == [[0.0, 0.0], [0.0, 0.0]]
    assert ones(1, 3) == [[1.0, 1.0, 1.0]]
    assert transpose(A) == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert add(A, A) == [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
    assert subtract(A, A) == zeros(2, 3)
    assert multiply(A, A) == [[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]
    assert scalar_mul(A, 2.0) == [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
    assert matmul(A, B) == [[22.0, 28.0], [49.0, 64.0]]
    assert add_bias(A, [[10.0, 20.0, 30.0]]) == [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]
    assert sum_all(A) == 21.0
    assert sum_axis0(A) == [[5.0, 7.0, 9.0]]
    assert mean(A) == 3.5
    assert map_matrix(A, lambda x: x * x) == [[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]

    print("Semua tes matrix lulus")
    tes_lanjutan()
