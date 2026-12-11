from network import init_network, forward, backward, seed, uniform
from optimizer import init_adam, adam_update
from loss import categorical_cross_entropy
from mnist_loader import load_dataset
from checkpoint import simpan_checkpoint, muat_checkpoint
from evaluate import evaluasi, tampilkan_perbandingan

LAYER_SIZES = [784, 128, 64, 10]

LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 5

BETA1 = 0.9
BETA2 = 0.999
EPSILON = 0.00000001

TRAIN_IMAGES_PATH = "data/train-images-idx3-ubyte"
TRAIN_LABELS_PATH = "data/train-labels-idx1-ubyte"
TEST_IMAGES_PATH = "data/t10k-images-idx3-ubyte"
TEST_LABELS_PATH = "data/t10k-labels-idx1-ubyte"

TRAIN_LIMIT = 320     # None = semua 60000 data
TEST_LIMIT = 1000     # None = semua 10000 data
SEED = 42
PRINT_EVERY = 5

CHECKPOINT_PATH = "model.txt"
LOAD_CHECKPOINT = False   # True = lanjut training dari model.txt

TAMPILKAN = 15


def acak_indeks(n):
    indeks = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(uniform() * (i + 1))
        indeks[i], indeks[j] = indeks[j], indeks[i]
    return indeks


def ambil_batch(X, Y, indeks, mulai, ukuran):
    pilihan = indeks[mulai:mulai + ukuran]
    return [X[i] for i in pilihan], [Y[i] for i in pilihan]


def train(X, Y, weights, biases):
    n = len(X)
    # weights + biases menggabungkan list, matriksnya tetap objek yang sama
    params = weights + biases
    state = init_adam(params)
    riwayat = []

    for epoch in range(1, EPOCHS + 1):
        indeks = acak_indeks(n)
        total_loss = 0.0
        nomor_batch = 0
        for mulai in range(0, n, BATCH_SIZE):
            Xb, Yb = ambil_batch(X, Y, indeks, mulai, BATCH_SIZE)

            probs, cache = forward(Xb, weights, biases)
            loss = categorical_cross_entropy(Yb, probs)
            gW, gb = backward(Yb, weights, cache)
            adam_update(params, gW + gb, state,
                        LEARNING_RATE, BETA1, BETA2, EPSILON)

            total_loss += loss * len(Xb)
            nomor_batch += 1
            if nomor_batch % PRINT_EVERY == 0:
                print("  epoch", epoch, "batch", nomor_batch, "loss batch =", round(loss, 4),
                      flush=True)

        rata = total_loss / n
        riwayat.append(rata)
        print("Epoch", epoch, "/", EPOCHS, "- loss rata-rata =", round(rata, 4), flush=True)
        simpan_checkpoint(CHECKPOINT_PATH, weights, biases)
        print("  checkpoint disimpan ke", CHECKPOINT_PATH, flush=True)
    return riwayat


def main():
    print("MNIST From Scratch")
    print("Arsitektur :", LAYER_SIZES)
    print("LR         :", LEARNING_RATE)
    print("Batch size :", BATCH_SIZE)
    print("Epochs     :", EPOCHS)
    print("Data train :", TRAIN_LIMIT)
    print("Data test  :", TEST_LIMIT)

    data = load_dataset(TRAIN_IMAGES_PATH, TRAIN_LABELS_PATH,
                        TEST_IMAGES_PATH, TEST_LABELS_PATH,
                        TRAIN_LIMIT, TEST_LIMIT)
    print("Data dimuat: train =", len(data["X_train"]), ", test =", len(data["X_test"]))

    seed(SEED)
    weights, biases = init_network(LAYER_SIZES)

    if LOAD_CHECKPOINT:
        try:
            weights, biases = muat_checkpoint(CHECKPOINT_PATH)
            print("Checkpoint dimuat dari", CHECKPOINT_PATH)
        except FileNotFoundError:
            print("Checkpoint tidak ditemukan, mulai dari bobot acak")

    akurasi_awal, _ = evaluasi(data["X_test"], data["y_test"], weights, biases)
    print("Akurasi testing SEBELUM training =", round(akurasi_awal * 100, 2), "%")

    probs, _ = forward(data["X_train"][:BATCH_SIZE], weights, biases)
    loss_awal = categorical_cross_entropy(data["Y_train"][:BATCH_SIZE], probs)
    print("Loss sebelum training (1 batch) =", round(loss_awal, 4), "(tebakan acak ~ 2.30)")

    riwayat = train(data["X_train"], data["Y_train"], weights, biases)

    if riwayat[-1] < riwayat[0]:
        print("OK: loss turun dari", round(riwayat[0], 4), "ke", round(riwayat[-1], 4))
    else:
        print("PERINGATAN: loss tidak turun, ada yang salah")

    w2, b2 = muat_checkpoint(CHECKPOINT_PATH)
    p_asli, _ = forward(data["X_train"][:BATCH_SIZE], weights, biases)
    p_muat, _ = forward(data["X_train"][:BATCH_SIZE], w2, b2)
    if p_asli == p_muat:
        print("OK: checkpoint identik dengan bobot di memori")
    else:
        print("PERINGATAN: checkpoint berbeda dari bobot di memori")

    akurasi, pred = evaluasi(data["X_test"], data["y_test"], weights, biases)
    benar = int(round(akurasi * len(pred)))
    print("Akurasi testing SESUDAH =", round(akurasi * 100, 2), "% (",
          benar, "dari", len(pred), "benar )")
    print("Contoh perbandingan label asli vs prediksi:")
    tampilkan_perbandingan(pred, data["y_test"], TAMPILKAN)


main()
