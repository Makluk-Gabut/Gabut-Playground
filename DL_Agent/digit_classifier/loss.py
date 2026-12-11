from matrix import shape

LN2 = 0.6931471805599453
EPS_LOG = 1e-12


def log(x):
    if x <= 0.0:
        raise ValueError("log: x harus > 0")
    # x = m * 2^e dengan m di [0.75, 1.5], lalu deret atanh untuk ln(m)
    e = 0
    while x > 1.5:
        x = x / 2.0
        e += 1
    while x < 0.75:
        x = x * 2.0
        e -= 1
    y = (x - 1.0) / (x + 1.0)
    y2 = y * y
    pangkat = y
    total = 0.0
    for n in range(1, 40, 2):
        total += pangkat / n
        pangkat = pangkat * y2
    return 2.0 * total + e * LN2


def categorical_cross_entropy(y_true, y_pred):
    if shape(y_true) != shape(y_pred):
        raise ValueError("loss: ukuran y_true dan y_pred berbeda")
    n = len(y_true)
    total = 0.0
    for i in range(n):
        for j in range(len(y_true[i])):
            if y_true[i][j] > 0.0:
                p = y_pred[i][j]
                if p < EPS_LOG:
                    p = EPS_LOG
                total += y_true[i][j] * log(p)
    return -total / n


if __name__ == "__main__":

    def dekat(x, y, tol=1e-9):
        return abs(x - y) <= tol

    assert dekat(log(1.0), 0.0)
    assert dekat(log(2.0), 0.6931471805599453)
    assert dekat(log(0.5), -0.6931471805599453)
    assert dekat(log(10.0), 2.302585092994046)
    assert dekat(log(0.1), -2.302585092994046)
    assert dekat(log(2.718281828459045), 1.0)
    assert dekat(log(1e-12), -27.631021115928547)
    assert dekat(log(1000000.0), 13.815510557964274)

    try:
        log(0.0)
        assert False
    except ValueError:
        pass

    assert dekat(categorical_cross_entropy([[0.0, 1.0, 0.0]], [[0.2, 0.7, 0.1]]),
                 0.35667494393873245)
    assert dekat(categorical_cross_entropy([[1.0, 0.0], [0.0, 1.0]],
                                           [[0.9, 0.1], [0.2, 0.8]]),
                 0.16425203348601799)

    seragam = [[0.1] * 10]
    satu_hot = [[0.0] * 9 + [1.0]]
    assert dekat(categorical_cross_entropy(satu_hot, seragam), 2.302585092994046)
    assert dekat(categorical_cross_entropy([[1.0, 0.0]], [[1.0, 0.0]]), 0.0)
    assert dekat(categorical_cross_entropy([[1.0, 0.0]], [[0.0, 1.0]]),
                 27.631021115928547)

    print("tes berhasil")
