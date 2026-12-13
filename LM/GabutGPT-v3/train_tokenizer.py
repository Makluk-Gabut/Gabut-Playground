import argparse
import time

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers

from data_sources import iter_docs, is_val

# Urutan menentukan ID: pad=0, eos=1, user=2, assistant=3, system=4, ...
SPECIAL_TOKENS = [
    "<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>",
    "<|reserved0|>", "<|reserved1|>", "<|reserved2|>",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--max_chars", type=int, default=300_000_000,
                    help="batas karakter teks untuk melatih BPE (RAM naik seiring nilai ini)")
    ap.add_argument("--max_docs_per_source", type=int, default=None)
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--val_permille", type=int, default=5)
    ap.add_argument("--out", default="tokenizer.json")
    args = ap.parse_args()

    if args.vocab_size % 64 != 0:
        print(f"[WARN] vocab_size {args.vocab_size} bukan kelipatan 64 (kurang ramah tensor core).")

    heldout = []

    def text_iter():
        total = 0
        for doc in iter_docs(args.sources, args.max_docs_per_source, args.min_chars, dedup=True):
            if is_val(doc, args.val_permille):
                if len(heldout) < 2000:
                    heldout.append(doc)
                continue
            yield doc
            total += len(doc)
            if total >= args.max_chars:
                break

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )

    t0 = time.time()
    tok.train_from_iterator(text_iter(), trainer=trainer)
    print(f"\nTraining tokenizer selesai dalam {(time.time() - t0) / 60:.1f} menit")

    tok.save(args.out)
    print(f"Tersimpan: {args.out}  | vocab = {tok.get_vocab_size()}")
    print("ID token spesial:", {s: tok.token_to_id(s) for s in SPECIAL_TOKENS})
    if tok.get_vocab_size() != args.vocab_size:
        print(f"[WARN] vocab akhir {tok.get_vocab_size()} != target {args.vocab_size} "
              f"(data terlalu sedikit untuk jumlah merge yang diminta)")

    # --- Statistik pada dokumen held-out ---
    if heldout:
        n_chars = sum(len(d) for d in heldout)
        n_bytes = sum(len(d.encode("utf-8")) for d in heldout)
        n_words = sum(len(d.split()) for d in heldout)
        encs = tok.encode_batch(heldout)
        n_tok = sum(len(e.ids) for e in encs)
        print(f"\nHeld-out: {len(heldout)} dokumen, {n_chars:,} karakter")
        print(f"  karakter / token : {n_chars / n_tok:.2f}")
        print(f"  byte / token     : {n_bytes / n_tok:.2f}")
        print(f"  token / kata     : {n_tok / max(n_words, 1):.2f}")

        bad = 0
        for d, e in zip(heldout[:200], encs[:200]):
            if tok.decode(e.ids, skip_special_tokens=False) != d:
                bad += 1
        print(f"  round-trip gagal : {bad}/{min(len(heldout), 200)} dokumen")
    else:
        print("[INFO] tidak ada dokumen held-out untuk statistik.")

    sample = "Indonesia adalah negara kepulauan terbesar di dunia."
    ids = tok.encode(sample).ids
    print(f"\nContoh: {sample!r}\n  -> {len(ids)} token: {[tok.id_to_token(i) for i in ids]}")


if __name__ == "__main__":
    main()
