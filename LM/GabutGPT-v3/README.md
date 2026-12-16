# GabutGPT-v3 (Billy)

Model bahasa GPT-style (\~50M parameter) khusus **Bahasa Indonesia**, dilatih dari nol dengan PyTorch. "GabutGPT" adalah nama seri, "Billy" adalah nama kode model v3 ini (nama itu juga dipakai di kode dan nama checkpoint).

## Ringkasan

| Item | Nilai |
| :---- | :---- |
| Parameter | \~50,1M (embedding 16384 x 640 ikut dihitung, weight tying) |
| Vocab | 16.384 (byte-level BPE, termasuk token spesial) |
| Konteks | 1024 token |
| Data train | \~1,0 miliar token (1.000.414.403) |
| Data val | 5.080.083 token (\~0,5% dokumen, dipisah per dokumen) |
| Token per iterasi | 8 x 8 x 1024 \= 65.536 |
| Target training | 15.259 iterasi (README lama) / `--max_iters 15300` (dipakai di notebook), \~1 epoch |
| Kecepatan | rata-rata \~22 ribu token/detik di log (sekitar 12 jam untuk 1 miliar token) |

## Arsitektur

- Decoder-only Transformer, 8 layer, `n_embd=640`, 10 head (`head_dim=64`), konteks 1024 token  
- RoPE, SwiGLU (`ffn_hidden=1728`), RMSNorm, QK-Norm, weight tying  
- Attention lewat `scaled_dot_product_attention` (Flash / mem-efficient dipilih otomatis oleh PyTorch)  
- Tokenizer byte-level BPE, vocab 16384 (termasuk token spesial)  
- Mixed precision: bf16 di GPU Ampere ke atas, fp16 \+ GradScaler di GPU lain (mis. T4)

## Isi folder

| File | Fungsi |
| :---- | :---- |
| `Billy.py` | Model, training, dan generasi teks |
| `generate_billy.py` | Skrip generasi mandiri: hanya butuh checkpoint \+ tokenizer, tanpa data training |
| `train_tokenizer.py` | Melatih tokenizer BPE 16k |
| `prepare_data.py` | Tokenisasi data ke `train.bin` / `val.bin` |
| `data_sources.py` | Pembaca data bersama (HuggingFace, file lokal), pembersihan teks, pembagian train/val |
| `spam_check.py` | Mengukur persentase spam judi online di `train.bin` (hanya membaca file) |
| `tokenizer.json` | Tokenizer hasil `train_tokenizer.py` |
| `logs/` | `train_log.csv` dan `samples.txt` |

## Instalasi

```sh
pip install torch tokenizers datasets
```

`datasets` hanya dibutuhkan kalau data diambil dari HuggingFace.

## Sumber data

Tiga sumber digabung secara round-robin (porsi dokumen sama per sumber):

- `hf:uonlp/CulturaX:id`  
- `hf:HuggingFaceFW/fineweb-2:ind_Latn`  
- `hf:wikimedia/wikipedia:20231101.id`

Selain `hf:...`, `--sources` juga menerima path lokal: folder, file `.txt`, `.jsonl`, atau `.jsonl.gz` (tiap baris JSON harus punya field `text`).

Pembersihan otomatis: normalisasi Unicode NFC, rapikan baris kosong, buang dokumen \< 200 karakter (`--min_chars`) atau yang kurang dari 70% berisi huruf/spasi.

## Langkah penggunaan

### 1\. Latih tokenizer

```sh
python train_tokenizer.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn hf:wikimedia/wikipedia:20231101.id \
  --vocab_size 16384 --max_chars 300000000 --out tokenizer.json
```

CulturaX bersifat gated: jalankan `hf auth login` (atau `huggingface-cli login` di versi lama) dan setujui ketentuannya di halaman dataset.

Hasil tokenizer v3 (diuji pada 333 dokumen held-out): 4,63 karakter/token, 4,65 byte/token, 1,55 token/kata, round-trip gagal 0/200 dokumen. Token spesial: `<|pad|>`\=0, `<|eos|>`\=1, `<|user|>`\=2, `<|assistant|>`\=3, `<|system|>`\=4, `<|reserved0..2|>`\=5-7. Training tokenizer memakai sekitar 3,4 menit.

### 2\. Siapkan data

> **Peringatan:** `prepare_data.py` membuka `train.bin` dan `val.bin` dengan mode tulis, jadi menjalankannya lagi di `--out_dir` yang sama **menimpa data lama** (file langsung dikosongkan di awal, bahkan sebelum data baru selesai diunduh). Kalau `data/` sudah berisi data yang bagus, jangan jalankan ulang tanpa menyalinnya dulu atau memakai `--out_dir` lain. Di Google Drive, versi lama masih bisa dipulihkan lewat Kelola versi (hanya sekitar 30 hari kalau tidak di-"Simpan selamanya").

```sh
python prepare_data.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn hf:wikimedia/wikipedia:20231101.id \
  --tokenizer tokenizer.json --out_dir data --max_tokens 1000000000
```

Hasilnya:

- `data/train.bin` dan `data/val.bin` (`uint16`), setiap dokumen diakhiri token `<|eos|>`  
- `data/meta.json` (jumlah token, vocab, `val_tokens_per_byte` \= 0,2169 untuk menghitung bits-per-byte)

Pembagian train/val dilakukan per dokumen (hash), jadi val tidak bocor ke train.

Opsi lain: `--val_permille` (default 5), `--max_docs_per_source`, `--min_chars` (default 200), `--dedup` (hapus duplikat persis, memakai RAM), `--batch_docs`.

### 3\. Training

```sh
python Billy.py --data_dir data --tokenizer tokenizer.json --max_iters 15300 --no_compile
```

Training otomatis lanjut dari `billy_latest.pt` kalau file itu ada. Tekan Ctrl+C kapan saja; checkpoint terakhir akan disimpan. (trauma mau copy paste log terus trainingnya berhenti)

Urutan data acak tanpa pengulangan dalam satu epoch dan murni fungsi dari nomor iterasi, jadi resume melanjutkan tepat dari posisi terakhir.

Opsi:

| Opsi | Keterangan |
| :---- | :---- |
| `--data_dir` | Folder data (default `data`) |
| `--tokenizer` | Path tokenizer (default `tokenizer.json`) |
| `--max_iters` | Ganti jumlah iterasi |
| `--no_compile` | Matikan `torch.compile` |
| `--generate_only` | Hanya generate teks dari checkpoint (lihat langkah 4\) |

### 4\. Generasi teks

Tanpa data training (hanya butuh `tokenizer.json` dan checkpoint):

```sh
python generate_billy.py --prompt "Indonesia adalah"
python generate_billy.py --interactive --temperature 0.7
python generate_billy.py --ckpt billy_latest.pt --max_new_tokens 300
```

Atau lewat `Billy.py`:

```sh
python Billy.py --generate_only --prompt "Indonesia adalah" --temperature 0.8 --max_new_tokens 200
```

Memakai `billy_best.pt` (val loss terendah); kalau tidak ada, memakai `billy_latest.pt`. Default sampling: temperature 0,8, top-k 50, top-p 0,9, repetition penalty 1,1, no-repeat 4-gram, KV cache.

### 5\. Cek spam judi di data

```sh
python spam_check.py --data data/train.bin --tokenizer tokenizer.json
```

Berguna karena data web Indonesia banyak berisi spam judi online (lihat catatan di bawah).

## Output training

| File | Isi |
| :---- | :---- |
| `billy_best.pt` | Checkpoint dengan val loss terbaik (\~600 MB) |
| `billy_latest.pt` | Checkpoint terakhir (dipakai untuk resume, \~600 MB) |
| `logs/train_log.csv` | step, loss, val loss, BPB, LR, grad norm, token/detik |
| `logs/samples.txt` | Contoh generasi otomatis tiap evaluasi (3 prompt) |

## Hasil training

Dari `logs/train_log.csv` (evaluasi tiap 250 iterasi, 40 batch). Loss dihitung per token; untuk membandingkan antar-model pakai BPB karena loss bergantung pada ukuran vocab.

| Step | Val loss | Val BPB |
| :---- | :---- | :---- |
| 0 | 9,823 | 3,074 |
| 250 | 5,784 | 1,810 |
| 1000 | 4,006 | 1,254 |
| 2000 | 3,733 | 1,168 |
| 4750 | 3,464 | 1,084 |
| 12000 | 3,173 | 0,993 |
| 13250 | 3,158 | 0,988 |
| 14500 | 3,149 | 0,986 |

- Checkpoint terbaik (`billy_best.pt`) dan terakhir (`billy_latest.pt`) sama-sama di **step 14.500**: val loss **3,149** (perplexity \~23,3), **0,986 BPB**. Nilai 14.500 diambil dari isi checkpoint, bukan dari CSV.  
- Log CSV yang tersimpan tidak lengkap: hanya mencakup step 0 sampai 4.760 dan 11.520 sampai 13.320. Checkpoint terakhir tersimpan di step 14.500, belum sampai target 15.259/15.300 iterasi.  
- Warmup 400 iterasi, learning rate puncak 5e-4 dengan cosine decay ke 10%. Grad norm turun dari \~4,8 di awal ke \~0,39 di akhir.

## Konfigurasi

Semua pengaturan ada di `BillyConfig` pada `Billy.py`. Yang paling sering diubah:

| Parameter | Default | Catatan |
| :---- | :---- | :---- |
| `batch_size` | 8 | Turunkan kalau kena OOM misalnya 4 |
| `grad_accum_steps` | 8 | Naikkan kalau `batch_size` diturunkan, supaya batch efektif tetap misalnya 16 |
| `max_iters` | 15259 | 8 x 8 x 1024 \= 65.536 token per iterasi, jadi 15259 iterasi \= \~1 miliar token (walau ga persis sama) |
| `learning_rate` | 5e-4 | Cosine decay ke 10%, warmup 400 iterasi |
| `dropout` | 0.0 | Naikkan (mis. 0.1) hanya kalau datanya kecil |
| `qk_norm` | True | Menstabilkan attention |
| `eval_interval` | 250 | Evaluasi \+ sampel otomatis |
| `save_interval` | 500 | Simpan `billy_latest.pt` |

Troubleshooting

- **OOM:** `batch_size` 4 dan `grad_accum_steps` 16\.  
- **Error saat compile atau iterasi pertama sangat lambat:** jalankan dengan `--no_compile`. Kompilasi memang butuh waktu di iterasi awal.  
- **`cannot mmap an empty file`:** `train.bin` atau `val.bin` berukuran 0 byte (data hilang/tertimpa). Jalankan ulang `prepare_data.py` atau pulihkan dari riwayat versi Drive.  
- **`vocab data != tokenizer`:** data dibuat dengan tokenizer lain. Jalankan ulang `prepare_data.py`.  
- **Grad norm tinggi (peringatan `[WARN]`):** turunkan `learning_rate` atau periksa kualitas data.  
- **Perbandingan antar-model:** gunakan BPB, bukan loss, karena loss bergantung pada ukuran vocab.

## Catatan

- Model ini kecil (50M) dan baru \~1 epoch, jadi teksnya lancar tapi sering ngarang fakta (halusinasi). Contoh: "Jakarta merupakan..." bisa berlanjut ke kota lain.  
- Data web mentah mengandung spam judi online. Pada sampel step 12.000, prompt "Indonesia adalah" menghasilkan teks situs togel. Pakai `spam_check.py` dan pertimbangkan menyaring data sebelum training berikutnya.  
- Kemungkinan di versi selanjutnya akan ada filter yang lebih ketat

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

&nbsp;

Gosh bro, banyak banget masalah di v3