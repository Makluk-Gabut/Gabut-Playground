import argparse
import json
import os
import time

import numpy as np
from tokenizers import Tokenizer

from data_sources import iter_docs, is_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--max_tokens", type=int, default=0, help="batas token train (0 = semua)")
    ap.add_argument("--val_permille", type=int, default=5, help="5 = ~0.5%% dokumen jadi val")
    ap.add_argument("--max_docs_per_source", type=int, default=None)
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--dedup", action="store_true", help="dedup exact (memakai RAM)")
    ap.add_argument("--batch_docs", type=int, default=2000)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|eos|>")
    vocab = tok.get_vocab_size()
    assert eos is not None, "token <|eos|> tidak ada di tokenizer"
    assert vocab < 65536, "vocab >= 65536 tidak muat di uint16"

    os.makedirs(args.out_dir, exist_ok=True)
    files = {
        "train": open(os.path.join(args.out_dir, "train.bin"), "wb"),
        "val": open(os.path.join(args.out_dir, "val.bin"), "wb"),
    }
    bufs = {"train": [], "val": []}
    n_tokens = {"train": 0, "val": 0}
    val_bytes = 0

    def flush(split):
        nonlocal val_bytes
        texts = bufs[split]
        if not texts:
            return
        encs = tok.encode_batch(texts)
        arr = np.concatenate([np.array(e.ids + [eos], dtype=np.uint16) for e in encs])
        arr.tofile(files[split])
        n_tokens[split] += len(arr)
        if split == "val":
            val_bytes += sum(len(t.encode("utf-8")) for t in texts)
        bufs[split] = []

    t0 = time.time()
    n_docs = 0
    for doc in iter_docs(args.sources, args.max_docs_per_source, args.min_chars, args.dedup):
        split = "val" if is_val(doc, args.val_permille) else "train"
        bufs[split].append(doc)
        n_docs += 1
        if len(bufs[split]) >= args.batch_docs:
            flush(split)
            if split == "train":
                dt = time.time() - t0
                print(f"  {n_docs:>10,} dok | train {n_tokens['train']:>14,} tok | "
                      f"val {n_tokens['val']:>11,} tok | {n_tokens['train'] / dt:,.0f} tok/s", flush=True)
                if args.max_tokens and n_tokens["train"] >= args.max_tokens:
                    break
    flush("train")
    flush("val")
    for f in files.values():
        f.close()

    tpb = n_tokens["val"] / max(val_bytes, 1)
    meta = {
        "vocab_size": vocab,
        "eos_id": eos,
        "dtype": "uint16",
        "train_tokens": n_tokens["train"],
        "val_tokens": n_tokens["val"],
        "val_bytes": val_bytes,
        "val_tokens_per_byte": tpb,
        "val_permille": args.val_permille,
        "sources": args.sources,
        "tokenizer": args.tokenizer,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSelesai.")
    print(f"  train : {n_tokens['train']:,} token")
    print(f"  val   : {n_tokens['val']:,} token  ({val_bytes:,} byte, {tpb:.4f} token/byte)")
    print(f"  waktu : {(time.time() - t0) / 60:.1f} menit")
    if n_tokens["val"] < 2_000_000:
        print("[WARN] val < 2M token; naikkan --val_permille supaya evaluasi lebih stabil.")


if __name__ == "__main__":
    main()
