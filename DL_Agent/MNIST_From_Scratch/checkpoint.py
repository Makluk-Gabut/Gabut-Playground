# Format: baris 1 = jumlah layer, lalu tiap matriks (bobot dulu, lalu bias):
# satu baris "baris kolom", diikuti satu baris teks per baris matriks.


def simpan_checkpoint(path, weights, biases):
    with open(path, "w") as f:
        f.write(str(len(weights)) + "\n")
        for M in weights + biases:
            f.write(str(len(M)) + " " + str(len(M[0])) + "\n")
            for baris in M:
                f.write(" ".join([repr(x) for x in baris]) + "\n")


def muat_checkpoint(path):
    with open(path, "r") as f:
        isi = f.read().split("\n")
    pos = 0
    jumlah = int(isi[pos])
    pos += 1
    matriks = []
    for _ in range(jumlah * 2):
        r, c = isi[pos].split(" ")
        r = int(r)
        c = int(c)
        pos += 1
        M = []
        for _ in range(r):
            baris = [float(x) for x in isi[pos].split(" ")]
            if len(baris) != c:
                raise ValueError("checkpoint rusak: jumlah kolom tidak cocok")
            M.append(baris)
            pos += 1
        matriks.append(M)
    return matriks[:jumlah], matriks[jumlah:]


if __name__ == "__main__":
    w = [[[0.1, -2.5], [0.00001, 3.0]], [[1.0], [2.0]]]
    b = [[[0.5, 0.25]], [[-0.125]]]
    simpan_checkpoint("/tmp/tes_ckpt.txt", w, b)
    w2, b2 = muat_checkpoint("/tmp/tes_ckpt.txt")
    assert w2 == w and b2 == b
    print("checkpoint lulus")
