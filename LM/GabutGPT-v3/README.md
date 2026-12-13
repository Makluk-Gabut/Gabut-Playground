# GabutGPT-v3 — Billy

Model bahasa GPT-style (~50M parameter) khusus **Bahasa Indonesia**, dilatih dari nol dengan PyTorch.

## Arsitektur

- Decoder-only Transformer, 8 layer, `n_embd=640`, 10 head (`head_dim=64`), konteks 1024 token
- RoPE, SwiGLU, RMSNorm, QK-Norm, weight tying
- Attention lewat `scaled_dot_product_attention` (Flash / mem-efficient dipilih otomatis oleh PyTorch)
- Tokenizer byte-level BPE, vocab 16384 (termasuk token spesial)
- Mixed precision: bf16 di GPU Ampere ke atas, fp16 + GradScaler di GPU lain (mis. T4)

## Isi folder

| File | Fungsi |
|---|---|
| `Billy.py` | Model, training, dan generasi teks |
| `train_tokenizer.py` | Melatih tokenizer BPE 16k |
| `prepare_data.py` | Tokenisasi data ke `train.bin` / `val.bin` |
| `data_sources.py` | Pembaca data bersama (HuggingFace, file lokal) |

## Instalasi

```bash
pip install torch tokenizers datasets
```

`datasets` hanya dibutuhkan kalau data diambil dari HuggingFace.

## Langkah penggunaan

### 1. Latih tokenizer

```bash
python train_tokenizer.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn \
  --vocab_size 16384 --out tokenizer.json
```

CulturaX bersifat gated: jalankan `huggingface-cli login` dan setujui ketentuannya di halaman dataset.
Skrip ini mencetak karakter per token, token per kata, dan hasil uji round-trip pada dokumen held-out.

### 2. Siapkan data

```bash
python prepare_data.py \
  --sources hf:uonlp/CulturaX:id hf:HuggingFaceFW/fineweb-2:ind_Latn \
  --tokenizer tokenizer.json --out_dir data --max_tokens 600000000
```

Hasilnya:

- `data/train.bin` dan `data/val.bin` (`uint16`), setiap dokumen diakhiri token `<|eos|>`
- `data/meta.json` (jumlah token, vocab, dan `val_tokens_per_byte` untuk menghitung bits-per-byte)

Pembagian train/val dilakukan per dokumen (hash), jadi val tidak bocor ke train.

### 3. Training

```bash
python Billy.py
```

Training otomatis lanjut dari `billy_latest.pt` kalau file itu ada. Tekan Ctrl+C kapan saja; checkpoint terakhir akan disimpan.

Opsi:

| Opsi | Keterangan |
|---|---|
| `--data_dir` | Folder data (default `data`) |
| `--tokenizer` | Path tokenizer (default `tokenizer.json`) |
| `--max_iters` | Ganti jumlah iterasi |
| `--no_compile` | Matikan `torch.compile` |

### 4. Generasi teks

```bash
python Billy.py --generate_only --prompt "Indonesia adalah" --temperature 0.8 --max_new_tokens 200
```

Memakai `billy_best.pt` (val loss terendah); kalau tidak ada, memakai `billy_latest.pt`.

## Output training

| File | Isi |
|---|---|
| `billy_best.pt` | Checkpoint dengan val loss terbaik |
| `billy_latest.pt` | Checkpoint terakhir (dipakai untuk resume) |
| `logs/train_log.csv` | step, loss, val loss, BPB, LR, grad norm, token/detik |
| `logs/samples.txt` | Contoh generasi otomatis tiap evaluasi |

## Konfigurasi

Semua pengaturan ada di `SiliconMindConfig` pada `Billy.py`. Yang paling sering diubah:

| Parameter | Default | Catatan |
|---|---|---|
| `batch_size` | 8 | Turunkan kalau kena OOM |
| `grad_accum_steps` | 8 | Naikkan kalau `batch_size` diturunkan, supaya batch efektif tetap |
| `max_iters` | 8000 | 8 x 8 x 1024 = 65.536 token per iterasi |
| `learning_rate` | 5e-4 | Cosine decay ke 10%, warmup 400 iterasi |
| `dropout` | 0.0 | Naikkan (mis. 0.1) hanya kalau datanya kecil |
| `qk_norm` | True | Menstabilkan attention |

## Troubleshooting

- **OOM:** `batch_size` 4 dan `grad_accum_steps` 16.
- **Error saat compile atau iterasi pertama sangat lambat:** jalankan dengan `--no_compile`. Kompilasi memang butuh waktu di iterasi awal.
- **`vocab data != tokenizer`:** data dibuat dengan tokenizer lain. Jalankan ulang `prepare_data.py`.
- **Grad norm tinggi (peringatan `[WARN]`):** turunkan `learning_rate` atau periksa kualitas data.
- **Perbandingan antar-model:** gunakan BPB, bukan loss, karena loss bergantung pada ukuran vocab.

## Catatan

- Ini masih README sementtara jadi kemungkinan akan ada perubahan lagi kedepannya
