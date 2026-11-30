from network import forward
from checkpoint import muat_checkpoint
from mnist_loader import load_images, load_labels

TEST_IMAGES_PATH = "data/t10k-images-idx3-ubyte"
TEST_LABELS_PATH = "data/t10k-labels-idx1-ubyte"
CHECKPOINT_PATH = "model.txt"
TEST_LIMIT = 1000
TAMPILKAN = 15


def prediksi(probs):
    hasil = []
    for baris in probs:
        terbaik = 0
        for j in range(1, len(baris)):
            if baris[j] > baris[terbaik]:
                terbaik = j
        hasil.append(terbaik)
    return hasil


def hitung_akurasi(pred, label):
    if len(pred) != len(label):
        raise ValueError("jumlah prediksi dan label berbeda")
    benar = 0
    for i in range(len(pred)):
        if pred[i] == label[i]:
            benar += 1
    return benar / len(pred)


def evaluasi(X, label, weights, biases, ukuran=100):
    semua_pred = []
    for mulai in range(0, len(X), ukuran):
        probs, _ = forward(X[mulai:mulai + ukuran], weights, biases)
        semua_pred = semua_pred + prediksi(probs)
    return hitung_akurasi(semua_pred, label), semua_pred


def tampilkan_perbandingan(pred, label, jumlah):
    print("  no | asli | prediksi | hasil")
    for i in range(min(jumlah, len(pred))):
        hasil = "benar" if pred[i] == label[i] else "SALAH"
        print("  ", i, "|", label[i], "   |", pred[i], "      |", hasil)


def tes_cepat_evaluasi():
    assert prediksi([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]) == [1, 0, 2]
    assert prediksi([[0.5, 0.5]]) == [0]
    assert hitung_akurasi([1, 0, 2], [1, 0, 1]) == 2.0 / 3.0
    assert hitung_akurasi([3, 3], [3, 3]) == 1.0
    assert hitung_akurasi([1, 2], [2, 1]) == 0.0
    print("tes fungsi evaluasi lulus")


def main():
    tes_cepat_evaluasi()
    weights, biases = muat_checkpoint(CHECKPOINT_PATH)
    print("Model dimuat dari", CHECKPOINT_PATH)
    X = load_images(TEST_IMAGES_PATH, TEST_LIMIT)
    y = load_labels(TEST_LABELS_PATH, TEST_LIMIT)
    print("Data testing:", len(X), "gambar")

    akurasi, pred = evaluasi(X, y, weights, biases)
    benar = int(round(akurasi * len(pred)))
    print("Akurasi testing =", round(akurasi * 100, 2), "% (",
          benar, "dari", len(pred), "benar )")
    print("Contoh perbandingan label asli vs prediksi:")
    tampilkan_perbandingan(pred, y, TAMPILKAN)


if __name__ == "__main__":
    main()
