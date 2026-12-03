"""Bandingkan strategi decoding (greedy vs berbagai sampling) untuk TorchLM-v2 (Bob).

Contoh (Colab, folder yang sama dengan test_prompts.py dan Bob.py):
    python compare_decoding.py
    python compare_decoding.py --samples 6 --max-new-tokens 150
    python compare_decoding.py --model-file Bob.py --checkpoint runs/bob_best.pt

Konsol hanya menampilkan tabel ringkasan; semua teks lengkap disimpan ke
<run-dir>/compare_decoding_<checkpoint>_<waktu>.txt dan .json.

Keterangan metrik (dihitung pada teks lanjutan, tanpa prompt):
  unik-3gram : porsi trigram kata yang unik (1.00 = tanpa repetisi)
  loop%      : persen keluaran yang mengandung 4-gram yang muncul >= 3 kali
  kata       : rata-rata jumlah kata (pendek berarti model berhenti sendiri lewat <eos>)
  fungsi-ID  : porsi kata fungsi Indonesia di antara kata fungsi Indonesia+Inggris
               (prompt Indonesia: makin tinggi makin baik; prompt Inggris: makin rendah = makin tidak bocor)
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))
from test_prompts import DEFAULT_RUN_DIR, PROMPTS, distinct_ngram, load_module

ID_STOP = set("yang dan di dengan untuk dari ini itu pada adalah dalam tidak akan juga atau oleh ke sebagai karena "
              "telah dapat para sudah ada mereka kami kita saya".split())
EN_STOP = set("the and of to in is that for with as on was are by this from be or it an at which not have has".split())

# (nama, argumen generate, deterministik?)
CONFIGS = [
    ("greedy",                   dict(temperature=1.0, top_k=1,  top_p=1.0,  repetition_penalty=1.0), True),
    ("greedy+penalti 1.2",       dict(temperature=1.0, top_k=1,  top_p=1.0,  repetition_penalty=1.2), True),
    ("murni (temp 1.0, tanpa filter)", dict(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0), False),
    ("temp 0.7, tanpa penalti",  dict(temperature=0.7, top_k=40, top_p=0.9,  repetition_penalty=1.0), False),
    ("konservatif (0.5, pen 1.1)", dict(temperature=0.5, top_k=40, top_p=0.9, repetition_penalty=1.1), False),
    ("seimbang (0.8, pen 1.1)",  dict(temperature=0.8, top_k=40, top_p=0.9,  repetition_penalty=1.1), False),
    ("kreatif (1.0, pen 1.1)",   dict(temperature=1.0, top_k=50, top_p=0.95, repetition_penalty=1.1), False),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=Path(DEFAULT_RUN_DIR))
    p.add_argument("--checkpoint", type=Path, default=None, help="Default: bob_best.pt (atau bob_latest.pt) di --run-dir")
    p.add_argument("--tokenizer", type=Path, default=None)
    p.add_argument("--model-file", type=Path, default=None,
                   help="Default: Bob.py, Bob_fixed_v2_1.py, atau Bob_fixed_v2.py di folder skrip ini")
    p.add_argument("--samples", type=int, default=4, help="Sampel per prompt untuk konfigurasi non-deterministik")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=None, help="Default: --run-dir")
    return p.parse_args()


def find_model_file(arg):
    if arg:
        return Path(arg)
    for name in ("Bob.py", "Bob_fixed_v2_1.py", "Bob_fixed_v2.py"):
        if (HERE / name).exists():
            return HERE / name
    raise FileNotFoundError(f"File model tidak ditemukan di {HERE} (pakai --model-file)")


def pick_checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    for name in ("bob_best.pt", "bob_latest.pt"):
        if (args.run_dir / name).exists():
            return args.run_dir / name
    raise FileNotFoundError(f"Tidak ada bob_best.pt / bob_latest.pt di {args.run_dir}")


def analyze(text, prompt):
    cont = text[len(prompt):] if text.startswith(prompt) else text
    words = cont.split()
    low = [w.strip(".,;:!?()\"'").lower() for w in words]
    id_hits = sum(w in ID_STOP for w in low)
    en_hits = sum(w in EN_STOP for w in low)
    grams4 = Counter(tuple(low[i:i + 4]) for i in range(len(low) - 3))
    return {
        "words": len(words),
        "d3": distinct_ngram(cont, 3),
        "loop": any(c >= 3 for c in grams4.values()),
        "id_share": id_hits / (id_hits + en_hits) if id_hits + en_hits else None,
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    args = parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    mod = load_module(find_model_file(args.model_file))
    ckpt_path = pick_checkpoint(args)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = mod.Config(**ckpt["model_config"])
    model = mod.Bob(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok_path = args.tokenizer or Path(ckpt.get("tokenizer_path", args.run_dir / "tokenizer.json"))
    if not Path(tok_path).exists():
        tok_path = args.run_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.add_special_tokens([mod.PAD_TOKEN, mod.BOS_TOKEN, mod.EOS_TOKEN])
    bos_id, eos_id = tokenizer.token_to_id(mod.BOS_TOKEN), tokenizer.token_to_id(mod.EOS_TOKEN)

    print(f"Checkpoint: {ckpt_path} | step {ckpt.get('step')} | val loss {ckpt.get('best_val_loss')}")
    total = sum(1 if det else args.samples for _, _, det in CONFIGS) * len(PROMPTS)
    print(f"Menghasilkan {total} teks ({len(CONFIGS)} konfigurasi x {len(PROMPTS)} prompt) ...", flush=True)

    records = []
    done = 0
    for lang, prompt in PROMPTS:
        for name, kw, det in CONFIGS:
            for k in range(1 if det else args.samples):
                torch.manual_seed(args.seed + k)
                text = model.generate(tokenizer, prompt, bos_id, eos_id, args.max_new_tokens, **kw)
                records.append({"lang": lang, "prompt": prompt, "config": name, "sample": k + 1,
                                "text": text, **analyze(text, prompt)})
                done += 1
                if done % 20 == 0:
                    print(f"  {done}/{total}", flush=True)

    summary = ["RINGKASAN PER KONFIGURASI",
               f"{'konfigurasi':32s} | {'Indonesia: unik-3g  loop%  kata  fungsi-ID':44s} | Inggris: unik-3g  loop%  kata  fungsi-ID"]
    for name, _, _ in CONFIGS:
        cells = []
        for lang in ("id", "en"):
            rs = [r for r in records if r["config"] == name and r["lang"] == lang]
            cells.append(f"{mean([r['d3'] for r in rs]):9.2f}  {100 * mean([r['loop'] for r in rs]):5.0f}  "
                         f"{mean([r['words'] for r in rs]):4.0f}  {mean([r['id_share'] for r in rs]):9.2f}")
        summary.append(f"{name:32s} | {cells[0]:44s} | {cells[1]}")
    summary_text = "\n".join(summary)
    print("\n" + summary_text)

    lines = [f"Checkpoint: {ckpt_path} | step {ckpt.get('step')} | val loss {ckpt.get('best_val_loss')}",
             f"Sampel/prompt (non-deterministik): {args.samples} | max token baru: {args.max_new_tokens} | seed {args.seed}",
             "", summary_text, ""]
    for lang, prompt in PROMPTS:
        lines.append(f"=== [{lang}] {prompt}")
        for name, _, _ in CONFIGS:
            for r in [x for x in records if x["prompt"] == prompt and x["config"] == name]:
                lines.append(f"--- {name} | sampel {r['sample']} | {r['words']} kata | unik-3gram {r['d3']:.2f}"
                             f"{' | LOOP' if r['loop'] else ''}")
                lines.append(r["text"])
                lines.append("")
    out_dir = args.out or args.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"compare_decoding_{Path(ckpt_path).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    (out_dir / f"{base}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{base}.json").write_text(json.dumps(
        {"checkpoint": str(ckpt_path), "step": ckpt.get("step"), "results": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nTeks lengkap tersimpan: {out_dir / (base + '.txt')}")


if __name__ == "__main__":
    main()
