# MNIST Digit Classifier From Scratch

Neural network untuk mengenali angka tulisan tangan 0-9 (dataset MNIST), dibuat dari nol dengan **Python murni**: tanpa NumPy, tanpa TensorFlow/PyTorch, bahkan tanpa `import math`. Semua operasi matriks, aktivasi, loss, backpropagation, optimizer Adam, dan parser file dataset ditulis sendiri.

Tujuan proyek ini adalah memahami cara kerja neural network sampai ke operasi paling dasar, bukan mengejar kecepatan atau akurasi tertinggi.

## Hasil

| Metrik | Nilai |
|---|---|
| Akurasi testing | **92,6%** (926 dari 1000 gambar testing pertama) |
| Arsitektur | 784 → 128 → 64 → 10 (sekitar 110 ribu parameter) |
| Training | 5 epoch, mini-batch 32, Adam, pada subset data training (`TRAIN_LIMIT` di `main.py`) |

Akurasi dihitung pada 1.000 gambar testing pertama (`TEST_LIMIT = 1000`). Ubah ke `None` untuk mengevaluasi seluruh 10.000 gambar.

## Aturan proyek

- Tidak memakai library apa pun, baik eksternal maupun standard library.
- Satu-satunya `import` yang ada adalah antar-file milik proyek ini (misalnya `from matrix import matmul`).
- Fungsi matematika yang biasanya ada di `math` dibuat sendiri: `exp`, `log`, dan `sqrt`.
- Bilangan acak dibuat sendiri (tanpa modul `random`).
- Dataset dibaca dengan parser format IDX buatan sendiri.

Hanya fitur dasar bahasa dan fungsi bawaan (`open`, `range`, `len`, `sum`, `print`, dan sejenisnya) yang dipakai.

## Struktur proyek

```text
MNIST_From_Scratch/
├── main.py          # konfigurasi dan training (jalankan ini)
├── evaluate.py      # prediksi dan akurasi pada data testing
├── predict.py       # inference: tampilkan gambar, probabilitas, dan tebakan
├── network.py       # inisialisasi bobot, forward pass, backpropagation
├── optimizer.py     # Adam
├── loss.py          # log() dan Categorical Cross Entropy
├── activation.py    # exp(), ReLU, turunan ReLU, Softmax
├── matrix.py        # operasi matriks dari nested list
├── mnist_loader.py  # parser IDX, normalisasi, one-hot
├── checkpoint.py    # simpan dan muat bobot (format teks)
└── data/            # tempat dataset MNIST (tidak disertakan)
```

## Kebutuhan

Hanya Python 3 dan dataset MNIST. Tidak ada `pip install`.

## Menyiapkan dataset

Unduh empat file MNIST ke folder `data/` dan buka kompresinya:

```text
data/train-images-idx3-ubyte    (47.040.016 byte)
data/train-labels-idx1-ubyte    (60.008 byte)
data/t10k-images-idx3-ubyte     (7.840.016 byte)
data/t10k-labels-idx1-ubyte     (10.008 byte)
```

Contoh di Linux/Colab:

```bash
cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  wget -q https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz -O $f.gz
done
gunzip -f *.gz
```

Ukuran file harus sama persis dengan di atas.

## Cara menjalankan

```bash
python main.py       # latih model, simpan model.txt, lalu evaluasi
python evaluate.py   # evaluasi model.txt tanpa training
python predict.py    # tampilkan beberapa gambar beserta prediksinya
```

Jalankan dari folder proyek, karena jalur dataset bersifat relatif (`data/...`).

### Di Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')

!cp -r /content/drive/MyDrive/MNIST_From_Scratch /content/MNIST_From_Scratch
%cd /content/MNIST_From_Scratch
# unduh dataset ke data/ seperti di atas, lalu:
!python -u main.py
```

Simpan `model.txt` ke Drive agar bobot tidak hilang saat sesi Colab berakhir (atur `CHECKPOINT_PATH` ke jalur di Drive).

## Konfigurasi

Semua pengaturan ada di bagian atas `main.py`:

| Nama | Nilai awal | Keterangan |
|---|---|---|
| `LAYER_SIZES` | `[784, 128, 64, 10]` | arsitektur |
| `LEARNING_RATE` | `0.001` | learning rate Adam |
| `BATCH_SIZE` | `32` | ukuran mini-batch |
| `EPOCHS` | `5` | jumlah epoch |
| `BETA1`, `BETA2`, `EPSILON` | `0.9`, `0.999`, `1e-8` | parameter Adam |
| `TRAIN_LIMIT` | `320` | jumlah data training yang dipakai (`None` = semua 60.000) |
| `TEST_LIMIT` | `1000` | jumlah data testing yang dipakai (`None` = semua 10.000) |
| `CHECKPOINT_PATH` | `model.txt` | lokasi penyimpanan bobot |
| `LOAD_CHECKPOINT` | `False` | `True` = lanjut training dari bobot tersimpan |

## Cara kerjanya

**Forward pass.** Untuk tiap layer `Z = A·W + b`. Hidden layer memakai ReLU, layer output memakai Softmax.

**Loss.** Categorical Cross Entropy: `L = -(1/N) Σ Σ y·ln(ŷ)`. Prediksi dibatasi minimal `1e-12` agar `ln(0)` tidak terjadi.

**Backpropagation.** Di output, `dZ = Ŷ - Y`. Lalu untuk tiap layer dari belakang ke depan: `dW = Aᵀ·dZ / N`, `db = rata-rata baris dZ`, dan gradien diteruskan dengan `dA = dZ·Wᵀ` dikali turunan ReLU. Kebenaran gradien diverifikasi dengan *gradient check* (dibandingkan dengan turunan numerik) di `network.py`.

**Adam.** Momentum `m` dan `v` dengan koreksi bias, update `θ ← θ - lr·m̂ / (√v̂ + ε)`.

**Inisialisasi bobot.** He Initialization (`σ = √(2/fan_in)`) untuk layer ReLU. Layer output memakai `σ = √(1/fan_in)` karena tidak diikuti ReLU. Bias diisi 0.

**Fungsi matematika buatan sendiri:**

| Fungsi | Metode |
|---|---|
| `exp(x)` | deret Taylor, argumen diperkecil lalu hasilnya dikuadratkan |
| `log(x)` | pecah `x = m·2^e`, lalu deret atanh untuk `ln(m)` |
| `sqrt(x)` | metode Newton |
| bilangan acak | LCG (`state = 1664525·state + 1013904223 mod 2³²`) |
| distribusi normal | jumlah 12 bilangan uniform dikurangi 6 |

**Parser IDX.** Membaca header big-endian, memvalidasi magic number (2051 untuk gambar, 2049 untuk label), menormalisasi pixel ke 0-1, dan mengubah label menjadi one-hot.

**Checkpoint.** `model.txt` adalah file teks berisi bobot dan bias. Float ditulis dengan `repr()` sehingga nilainya kembali persis sama saat dibaca.

## Pengujian

Setiap file punya tes sendiri yang dijalankan langsung:

```bash
python matrix.py
python activation.py
python loss.py
python checkpoint.py
python optimizer.py
python network.py      # termasuk gradient check
python mnist_loader.py # butuh dataset di data/
```

## Catatan kinerja

Python murni jauh lebih lambat daripada NumPy. Di Google Colab, satu langkah training (batch 32) memakan sekitar 0,8 detik. Perkiraan waktu untuk 5 epoch:

| `TRAIN_LIMIT` | Perkiraan waktu |
|---|---|
| 320 | sekitar 40 detik |
| 3.200 | sekitar 7 menit |
| 6.400 | sekitar 14 menit |
| 60.000 | sekitar 2 jam |

Checkpoint disimpan di akhir tiap epoch, jadi training yang terputus tidak hilang seluruhnya.

## Keterbatasan

- Hanya arsitektur MLP dengan ReLU dan Softmax.
- Tidak ada validation set, regularisasi, atau learning rate schedule.
- Checkpoint tidak menyimpan momentum Adam, jadi melanjutkan training dari `model.txt` memulai Adam dari nol.
- Kecepatan training dibatasi oleh Python murni.
