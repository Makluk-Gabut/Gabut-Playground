from matrix import shape, map_matrix


def exp(x):
    if x < -700.0:
        return 0.0
    if x > 700.0:
        x = 700.0
    # perkecil x dulu supaya deret Taylor akurat
    k = 0
    while x > 0.5 or x < -0.5:
        x = x / 2.0
        k += 1
    term = 1.0
    total = 1.0
    for n in range(1, 15):
        term = term * x / n
        total += term
    # kuadratkan k kali untuk mengembalikan skala
    for _ in range(k):
        total = total * total
    return total


def relu(a):
    return map_matrix(a, lambda x: x if x > 0.0 else 0.0)


def relu_derivative(a):
    return map_matrix(a, lambda x: 1.0 if x > 0.0 else 0.0)


def softmax(a):
    rows, cols = shape(a)
    hasil = []
    for i in range(rows):
        baris = a[i]
        maks = baris[0]
        for x in baris:
            if x > maks:
                maks = x
        eksp = [exp(x - maks) for x in baris]
        total = 0.0
        for e in eksp:
            total += e
        hasil.append([e / total for e in eksp])
    return hasil


if __name__ == "__main__":

    def dekat(x, y, tol=1e-9):
        return abs(x - y) <= tol

    assert dekat(exp(0.0), 1.0)
    assert dekat(exp(1.0), 2.718281828459045)
    assert dekat(exp(-1.0), 0.36787944117144233)
    assert dekat(exp(10.0), 22026.465794806718, 1e-6)
    assert exp(-1000.0) == 0.0

    X = [[-1.0, 0.0, 2.0], [3.0, -4.0, 0.5]]
    assert relu(X) == [[0.0, 0.0, 2.0], [3.0, 0.0, 0.5]]
    assert relu_derivative(X) == [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]

    s = softmax([[1.0, 2.0, 3.0]])
    assert dekat(s[0][0], 0.09003057317038046)
    assert dekat(s[0][1], 0.24472847105479764)
    assert dekat(s[0][2], 0.6652409557748219)

    s2 = softmax([[0.5, -2.0, 7.0, 1.0], [3.0, 3.0, 3.0, 3.0]])
    assert shape(s2) == (2, 4)
    for baris in s2:
        assert dekat(sum(baris), 1.0, 1e-12)
        for p in baris:
            assert p > 0.0
    assert dekat(s2[1][0], 0.25)

    s3 = softmax([[1000.0, 1001.0, 1002.0]])
    assert dekat(s3[0][0], 0.09003057317038046)
    assert dekat(s3[0][2], 0.6652409557748219)

    print("izi banget")
