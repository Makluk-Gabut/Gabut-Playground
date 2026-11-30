MAGIC_GAMBAR = 2051
MAGIC_LABEL = 2049


def _int32(data, pos):
    # angka disimpan big-endian
    return (data[pos] << 24) | (data[pos + 1] << 16) | (data[pos + 2] << 8) | data[pos + 3]


def header_gambar(path):
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 16:
        raise ValueError("file gambar terlalu pendek: " + path)
    magic = _int32(head, 0)
    if magic != MAGIC_GAMBAR:
        raise ValueError("magic number gambar salah: " + str(magic) + " (harusnya 2051)")
    return _int32(head, 4), _int32(head, 8), _int32(head, 12)


def header_label(path):
    with open(path, "rb") as f:
        head = f.read(8)
    if len(head) < 8:
        raise ValueError("file label terlalu pendek: " + path)
    magic = _int32(head, 0)
    if magic != MAGIC_LABEL:
        raise ValueError("magic number label salah: " + str(magic) + " (harusnya 2049)")
    return _int32(head, 4)


def load_images(path, limit=None):
    n, baris, kolom = header_gambar(path)
    if limit is not None and limit < n:
        n = limit
    ukuran = baris * kolom
    with open(path, "rb") as f:
        f.read(16)
        data = f.read(n * ukuran)
    if len(data) != n * ukuran:
        raise ValueError("file gambar terpotong")
    gambar = []
    for i in range(n):
        awal = i * ukuran
        gambar.append([p / 255.0 for p in data[awal:awal + ukuran]])
    return gambar


def load_labels(path, limit=None):
    n = header_label(path)
    if limit is not None and limit < n:
        n = limit
    with open(path, "rb") as f:
        f.read(8)
        data = f.read(n)
    if len(data) != n:
        raise ValueError("file label terpotong")
    return [int(b) for b in data]


def one_hot(labels, jumlah_kelas=10):
    hasil = []
    for y in labels:
        if y < 0 or y >= jumlah_kelas:
            raise ValueError("label di luar rentang: " + str(y))
        baris = [0.0] * jumlah_kelas
        baris[y] = 1.0
        hasil.append(baris)
    return hasil


def load_dataset(train_img, train_lbl, test_img, test_lbl,
                 train_limit=None, test_limit=None):
    X_train = load_images(train_img, train_limit)
    y_train = load_labels(train_lbl, train_limit)
    X_test = load_images(test_img, test_limit)
    y_test = load_labels(test_lbl, test_limit)
    if len(X_train) != len(y_train):
        raise ValueError("jumlah gambar dan label training berbeda")
    if len(X_test) != len(y_test):
        raise ValueError("jumlah gambar dan label testing berbeda")
    return {
        "X_train": X_train, "Y_train": one_hot(y_train), "y_train": y_train,
        "X_test": X_test, "Y_test": one_hot(y_test), "y_test": y_test,
    }


def tampilkan(gambar, baris=28, kolom=28):
    for i in range(baris):
        teks = ""
        for j in range(kolom):
            p = gambar[i * kolom + j]
            if p > 0.75:
                teks += "#"
            elif p > 0.4:
                teks += "+"
            elif p > 0.1:
                teks += "."
            else:
                teks += " "
        print(teks)


if __name__ == "__main__":

    def dekat(x, y, tol=1e-12):
        return abs(x - y) <= tol

    with open("/tmp/tes_gambar.idx", "wb") as f:
        f.write(bytes([0, 0, 8, 3,  0, 0, 0, 2,  0, 0, 0, 2,  0, 0, 0, 2,
                       0, 255, 51, 102,  255, 0, 0, 255]))
    with open("/tmp/tes_label.idx", "wb") as f:
        f.write(bytes([0, 0, 8, 1,  0, 0, 0, 3,  3, 0, 9]))
    with open("/tmp/tes_salah.idx", "wb") as f:
        f.write(bytes([0, 0, 8, 9,  0, 0, 0, 1,  0, 0, 0, 1,  0, 0, 0, 1,  0]))

    assert header_gambar("/tmp/tes_gambar.idx") == (2, 2, 2)
    assert header_label("/tmp/tes_label.idx") == 3

    img = load_images("/tmp/tes_gambar.idx")
    assert len(img) == 2 and len(img[0]) == 4
    assert img[0] == [0.0, 1.0, 51 / 255.0, 102 / 255.0]
    assert dekat(img[0][2], 0.2) and dekat(img[0][3], 0.4)
    assert img[1] == [1.0, 0.0, 0.0, 1.0]
    assert len(load_images("/tmp/tes_gambar.idx", limit=1)) == 1

    assert load_labels("/tmp/tes_label.idx") == [3, 0, 9]
    assert load_labels("/tmp/tes_label.idx", limit=2) == [3, 0]

    oh = one_hot([3, 0])
    assert oh[0] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert oh[1][0] == 1.0 and sum(oh[1]) == 1.0

    for fungsi in (header_gambar, header_label):
        try:
            fungsi("/tmp/tes_salah.idx")
            assert False
        except ValueError:
            pass
    try:
        one_hot([10])
        assert False
    except ValueError:
        pass

    print("loader (tes buatan tangan) lulus")

    TRAIN_IMG = "data/train-images-idx3-ubyte"
    TRAIN_LBL = "data/train-labels-idx1-ubyte"
    TEST_IMG = "data/t10k-images-idx3-ubyte"
    TEST_LBL = "data/t10k-labels-idx1-ubyte"

    assert header_gambar(TRAIN_IMG) == (60000, 28, 28)
    assert header_label(TRAIN_LBL) == 60000
    assert header_gambar(TEST_IMG) == (10000, 28, 28)
    assert header_label(TEST_LBL) == 10000

    data = load_dataset(TRAIN_IMG, TRAIN_LBL, TEST_IMG, TEST_LBL,
                        train_limit=100, test_limit=50)
    assert len(data["X_train"]) == 100 and len(data["Y_train"]) == 100
    assert len(data["X_test"]) == 50 and len(data["Y_test"]) == 50
    assert len(data["X_train"][0]) == 784
    assert data["y_train"][:5] == [5, 0, 4, 1, 9]
    assert data["y_test"][:5] == [7, 2, 1, 0, 4]
    for gbr in data["X_train"]:
        assert min(gbr) >= 0.0 and max(gbr) <= 1.0
    assert max(data["X_train"][0]) > 0.9
    assert data["X_train"][0][0] == 0.0
    for baris in data["Y_train"]:
        assert sum(baris) == 1.0

    print("gambar pertama, label asli =", data["y_train"][0])
    tampilkan(data["X_train"][0])
    print("loader (data asli) lulus")
