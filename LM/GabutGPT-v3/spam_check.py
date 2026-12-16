"""
spam_check.py - ukur seberapa banyak spam judi online di data latihmu (train.bin).

Cara kerja: ambil sampel acak potongan teks dari train.bin, ubah kembali jadi teks dengan
tokenizer, lalu hitung kata kunci judi. Hasilnya angka persentase + contoh, supaya kamu bisa
memutuskan apakah data perlu disaring sebelum/selama training.

Tidak mengubah apa pun dan tidak menyentuh training yang sedang jalan (hanya membaca file).

Contoh (CPU saja, tidak butuh GPU):
    python spam_check.py --data data/train.bin --tokenizer tokenizer.json
    python spam_check.py --data data/train.bin --tokenizer tokenizer.json --n 20000 --examples 8

Tips kecepatan: kalau train.bin ada di Google Drive, salin dulu ke disk lokal Colab
(!cp /content/drive/MyDrive/.../data/train.bin /content/train.bin) atau pakai --n kecil.
"""
import argparse
import random
import re
from collections import Counter

import numpy as np

# Kata kunci KUAT: hampir hanya muncul di spam judi, jarang di teks biasa.
STRONG = [
    "slot gacor", "gacor", "maxwin", "situs slot", "slot online", "slot88", "slot demo", "rtp slot",
    "daftar slot", "agen slot", "link slot", "togel", "toto macau", "bandar togel", "bo togel",
    "judi online", "judi slot", "judi bola", "bandar bola", "situs judi", "agen judi", "judol",
    "scatter hitam", "pragmatic play", "sbobet", "joker123", "link alternatif", "bocoran slot",
    "slot pulsa", "deposit pulsa", "casino online", "poker online", "sabung ayam",
]
# Kata kunci LEMAH: bisa muncul wajar (berita, Wikipedia, kamus).
WEAK = ["judi", "perjudian", "kasino", "casino", "poker", "taruhan", "jackpot", "bandar", "togel", "slot"]

_strong_re = re.compile("|".join(re.escape(k) for k in sorted(STRONG, key=len, reverse=True)), re.IGNORECASE)
_weak_re = re.compile(r"\b(" + "|".join(WEAK) + r")\b", re.IGNORECASE)


def score(text):
    """Kembalikan (jumlah kata kunci kuat, jumlah kata kunci lemah, Counter kata kunci kuat)."""
    strong = Counter(m.group(0).lower() for m in _strong_re.finditer(text))
    weak = len(_weak_re.findall(text))
    return sum(strong.values()), weak, strong


def is_gambling_spam(text, min_strong=3):
    """Aturan sederhana: banyak kata kunci kuat dalam satu potongan = hampir pasti spam judi."""
    return score(text)[0] >= min_strong


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path train.bin (uint16)")
    ap.add_argument("--tokenizer", required=True, help="path tokenizer.json")
    ap.add_argument("--n", type=int, default=10000, help="jumlah potongan acak yang diperiksa")
    ap.add_argument("--window", type=int, default=1024, help="panjang tiap potongan (token)")
    ap.add_argument("--min-strong", type=int, default=3, help="ambang kata kunci kuat untuk dianggap spam")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|eos|>")
    if eos is None:
        print("[WARN] token <|eos|> tidak ada di tokenizer; potongan tidak bisa dipecah per dokumen.")
    data = np.memmap(args.data, dtype=np.uint16, mode="r")
    print(f"Data: {len(data):,} token | memeriksa {args.n:,} potongan x {args.window} token\n")

    rng = random.Random(args.seed)
    kw_counter = Counter()
    flagged = []
    spam_share, any_share = [], []           # per potongan: porsi token dari dokumen spam / yang menyebut judi
    for _ in range(args.n):
        i = rng.randrange(0, len(data) - args.window - 1)
        ids = data[i:i + args.window].astype(np.int64)
        # pecah per dokumen di token <|eos|> supaya satu potongan yang memotong 2 dokumen dinilai terpisah
        cuts = np.flatnonzero(ids == eos) if eos is not None else np.array([], dtype=np.int64)
        segments = np.split(ids, cuts + 1) if len(cuts) else [ids]
        total = spam_tok = any_tok = 0
        for seg in segments:
            seg = seg[seg != eos] if eos is not None else seg
            if len(seg) == 0:
                continue
            text = tok.decode(seg.tolist())
            s, w, strong = score(text)
            total += len(seg)
            if s or w:
                any_tok += len(seg)
            if s >= args.min_strong:
                spam_tok += len(seg)
                flagged.append((s, text))
            kw_counter.update(strong)
        if total:
            spam_share.append(spam_tok / total)
            any_share.append(any_tok / total)

    def summarize(xs):
        a = np.array(xs)
        return f"{100 * a.mean():.2f}% (+/- {100 * 1.96 * a.std() / len(a) ** 0.5:.2f}%)"

    print(f"Porsi TOKEN dari dokumen yang menyebut kata kunci judi apa pun : {summarize(any_share)}")
    print(f"Porsi TOKEN dari dokumen yang tampak spam judi                 : {summarize(spam_share)}"
          f"   (>= {args.min_strong} kata kunci kuat)")
    est = float(np.mean(spam_share)) * len(data) / 1e6
    print(f"Perkiraan token spam di seluruh data                           : ~{est:,.1f} juta dari {len(data) / 1e6:,.0f} juta\n")
    if kw_counter:
        print("Kata kunci kuat yang paling sering:")
        for k, c in kw_counter.most_common(10):
            print(f"  {k:<18} {c}")
    if flagged:
        print(f"\nContoh dokumen yang ditandai spam ({min(args.examples, len(flagged))} dari {len(flagged)}):")
        for s, text in rng.sample(flagged, min(args.examples, len(flagged))):
            print(f"  [{s} kata kunci] {text[:220].strip()!r}")
    print("\nCatatan: angka ini perkiraan dari sampel acak. Daftar kata kunci sengaja konservatif; "
          "spam yang memakai istilah lain tidak terhitung, dan dokumen yang terpotong di tepi potongan "
          "bisa terlewat.")


if __name__ == "__main__":
    main()
