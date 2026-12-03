# TorchLM-v2 (Bob)

Model bahasa kecil berbahasa Indonesia dengan sekitar 20 juta parameter, dilatih dari nol memakai PyTorch. Ini versi kedua dari seri TorchLM, proyek pribadi untuk belajar membangun model bahasa dari awal. Nama modelnya Bob.

> Ini model eksperimen. Kalimatnya cukup lancar, tetapi faktanya sering salah, dan ia bukan model chat atau model yang mengikuti instruksi. Baca bagian [Keterbatasan](#keterbatasan) sebelum memakainya.

## Ringkasan

| | |
|---|---|
| Arsitektur | Transformer decoder dengan 6 layer, 8 head, dimensi 512, FFN SwiGLU (1024), RoPE, LayerNorm sebelum sublayer, dan embedding yang dibagi dengan LM head |
| Parameter | 19.965.440 |
| Vocab | 8.195 token (BPE tingkat byte) |
| Context | 1.024 token |
| Data | sekitar 627 juta token train dan 33 juta token validation, bahasa Indonesia |
| Training | 9.300 step, batch 42 kali 1.024 token (sekitar 400 juta token), 2 jam 53 menit di satu GPU T4 |
| Hasil akhir | val loss 3,287 dan perplexity 26,77 |

## Seri TorchLM

| Versi | Model | Keterangan |
|---|---|---|
| v1 | Leo | Dilatih dengan karya Shakespeare berbahasa Inggris |
| v2 | Bob | Bahasa Indonesia, sekitar 20 juta parameter (repo ini) |
| v3 | rencana | Model lebih besar (sekitar 50 juta) dengan data lebih banyak dan lebih bersih |
| v4 | rencana | Belum ditentukan |

## Hasil

### Kurva validasi

Loss validasi diestimasi dari 50 batch acak.

| Step | Val loss | Perplexity |
|---:|---:|---:|
| 1.000 | 4,0963 | 60,12 |
| 2.000 | 3,7400 | 42,10 |
| 3.000 | 3,6226 | 37,44 |
| 4.000 | 3,4966 | 33,00 |
| 5.000 | 3,5042 | 33,26 |
| 6.000 | 3,4475 | 31,42 |
| 7.000 | 3,3805 | 29,38 |
| 8.000 | 3,3491 | 28,48 |
| 9.000 | 3,3313 | 27,98 |
| 9.300 | 3,2872 | 26,77 |

Train loss akhir adalah 3,2955, hampir sama dengan val loss, jadi tidak ada tanda overfitting. Gradient norm stabil di antara 0,45 dan 0,52 sepanjang training. Dengan 9.300 step model baru melihat sekitar 0,64 epoch dari data train. Percobaan sebelum perbaikan (dijelaskan di bawah) berhenti di val loss sekitar 3,76 dengan konfigurasi yang berbeda: batch 80, context 512, dan 13.000 step.

### Kualitas teks

Model diuji dengan 7 prompt, 5 berbahasa Indonesia dan 2 berbahasa Inggris. Tiap prompt dijalankan sekali dengan greedy dan tiga kali dengan sampling (`temperature 0.8`, `top-k 40`, `top-p 0.9`, `repetition-penalty 1.1`). Skor unik 3 gram bernilai 1,00 jika tidak ada pengulangan, dan makin kecil berarti makin repetitif.

| Mode | Prompt Indonesia | Prompt Inggris |
|---|---:|---:|
| Greedy | 0,13 sampai 0,23 | 0,17 sampai 0,28 |
| Sampling (rata rata) | 0,98 | 0,98 |

Decoding greedy selalu masuk ke loop dan mengulang kalimat yang sama. Itu wajar untuk model sekecil ini. Dengan sampling, teks berbahasa Indonesia lancar dan tata bahasanya cukup rapi, tetapi koherensinya hanya bertahan satu sampai dua kalimat sebelum topik bergeser. Bahasa Inggris tidak berfungsi karena datanya berbahasa Indonesia, dan keluarannya kadang berpindah ke bahasa Indonesia di tengah kalimat.

Contoh sampling dengan prompt "Indonesia adalah negara yang":

> Indonesia adalah negara yang kaya dengan budaya dan sejarah. Negara Indonesia menjadi salah satu negara yang menjadi sumber kekayaan dunia. Negara ini memiliki penduduk yang sangat banyak. [...]

Contoh greedy dengan prompt yang sama:

> Indonesia adalah negara yang memiliki banyak sekali kekayaan alam yang sangat luar biasa. Negara ini memiliki banyak sekali kekayaan alam yang sangat luar biasa. Negara ini memiliki banyak sekali kekayaan alam yang sangat luar biasa. [...]

Contoh kegagalan faktual dari sampling: "...dimulai pada tahun 1968 oleh seorang pemuda bernama Tyrannus Kinetislav...". Nama dan tahunnya dikarang oleh model.

Log training lengkap ada di `TorchLM-v2_training_log.txt`. Hasil tes prompt bisa dibuat ulang dengan `test_prompts.py` dan `compare_decoding.py`.

## Arsitektur dan konfigurasi training

| | |
|---|---|
| Optimizer | AdamW dengan betas 0,9 dan 0,95, weight decay 0,1 hanya untuk matriks bobot |
| Learning rate | warmup linear 500 step, puncak 6e-4, lalu cosine decay sampai 6e-5 di step 9.300 |
| Gradient clipping | 1,0 |
| Dropout | 0,0 |
| Presisi | mixed precision (`--precision auto`) |
| Memori | activation checkpointing dan fused AdamW |
| Inisialisasi | normal dengan std 0,02, proyeksi residual diskalakan 1/√(2 kali jumlah layer) |
| Pemisahan data | per dokumen, 95% train dan 5% validation |

## Perbaikan penting selama pengembangan

Percobaan awal v2 menghasilkan teks yang repetitif dan melantur. Audit menemukan tiga penyebab utama.

Pertama, RoPE salah. Sudut posisi disusun dengan `cat` (setengah demi setengah), sedangkan rotasinya memasangkan elemen genap dan ganjil yang bersebelahan. Akibatnya norm vektor tidak terjaga, dengan selisih maksimum 0,915. Perbaikannya memakai `angles.repeat_interleave(2, dim=-1)`.

Kedua, bobot tidak diinisialisasi. Embedding memakai distribusi normal standar dan dibagi dengan LM head, sehingga loss awal pada model acak sekitar 483, jauh di atas nilai wajar ln(vocab) yang sekitar 9,0. Setelah diperbaiki, loss awal menjadi 9,08.

Ketiga, learning rate konstan. Ditambahkan warmup, cosine decay, serta pencatatan learning rate dan gradient norm.

Perbaikan kecil lainnya: evaluasi memakai 50 batch (sebelumnya 5), dropout diturunkan menjadi 0, dan `generate()` mendapat top-p serta repetition penalty.

## Cara pakai

Pasang dependensi:

```bash
pip install -r requirements.txt
```

Untuk GPU, pasang PyTorch sesuai petunjuk di https://pytorch.org/get-started/locally/.

Checkpoint `bob_best.pt` (sekitar 229 MB) tidak disertakan di repo ini karena ukurannya. Tautan unduhannya disediakan terpisah. Setelah diunduh, letakkan di folder `runs/`.

Jalankan tes 7 prompt:

```bash
python test_prompts.py --run-dir runs --model-file Bob.py --tokenizer tokenizer.json
```

Bandingkan beberapa strategi decoding:

```bash
python compare_decoding.py --run-dir runs --model-file Bob.py --tokenizer tokenizer.json
```

Hasilnya disimpan sebagai file `.txt` dan `.json` di folder `runs/`. Pengaturan sampling bisa diubah lewat `--temperature`, `--top-k`, `--top-p`, dan `--repetition-penalty`. Token khusus `<|pad|>`, `<|bos|>`, dan `<|eos|>` ditambahkan saat dijalankan lewat `add_special_tokens`, dan kedua skrip di atas sudah melakukannya, sehingga ukuran vocab menjadi 8.195.

## Melatih ulang

`Bob.py` berisi model sekaligus skrip training. Data berupa file JSONL dengan kolom `text`, dan kolom `title` bersifat opsional.

```bash
python Bob.py --data data/train.jsonl --output-dir runs --tokenizer tokenizer.json \
    --block-size 1024 --batch-size 42 --steps 9300 --require-gpu
```

Jalankan `python Bob.py --help` untuk melihat semua opsi, termasuk learning rate, warmup, dan resume. Cache token (`train.bin` dan `validation.bin`) dibuat otomatis di `--output-dir` pada run pertama. Training bisa dilanjutkan dengan `--resume runs/bob_latest.pt`.

## Struktur repo

```
Bob.py                        model dan skrip training
test_prompts.py               tes 7 prompt (5 Indonesia, 2 Inggris)
compare_decoding.py           perbandingan greedy dan sampling
config.json                   konfigurasi model
tokenizer.json                tokenizer BPE
training.csv                  catatan loss tiap evaluasi
loss_curve.png                kurva loss
TorchLM-v2_training_log.txt   log training lengkap
requirements.txt
```

Checkpoint (`*.pt`) dan cache token (`*.bin`) tidak ada di repo karena ukurannya besar.

## Keterbatasan

Model ini sangat kecil. Kalimatnya lancar, tetapi fakta, nama, dan angkanya sering dikarang, jadi jangan dipakai sebagai sumber informasi. Ia adalah base model, artinya hanya melanjutkan teks dan tidak menjawab pertanyaan atau mengikuti instruksi. Bahasa Inggrisnya hampir tidak berfungsi. Topik biasanya bergeser setelah satu sampai dua kalimat, dan decoding greedy mudah masuk ke loop. Model belum melalui penyaringan keamanan atau penyelarasan apa pun, dan karena dilatih dari teks web atau ensiklopedia, keluarannya bisa memuat bias atau konten yang tidak pantas.

## Data dan lisensi

Sumber data: _[isi sumber dataset akhir]_. Formatnya JSONL berbahasa Indonesia dan dipisah per dokumen, dengan 95% untuk train (sekitar 627 juta token) dan 5% untuk validation (sekitar 33 juta token).

Lisensi kode: _[pilih lisensi, misalnya MIT, lalu tambahkan file LICENSE]_.

Lisensi bobot: model dilatih dari teks yang mungkin berlisensi CC BY-SA, misalnya Wikipedia. Periksa ketentuan dataset yang dipakai sebelum menggunakan atau menyebarkan bobot.

## Rencana

Untuk v3, rencananya memakai model yang lebih besar dengan data yang disaring lebih ketat dan dari lebih banyak sumber, serta menilainya dengan perplexity pada validation set yang sama di semua versi. Checkpoint juga akan disimpan di beberapa titik training, tidak hanya yang terakhir, supaya bisa dianalisis.
