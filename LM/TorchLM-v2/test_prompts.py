"""Tes 7 prompt (5 Indonesia + 2 Inggris) untuk TorchLM-v2 (Bob).

Contoh (Colab, folder yang sama dengan Bob_fixed_v2_1.py):
    python test_prompts.py
    python test_prompts.py --samples 5 --temperature 0.7
    python test_prompts.py --checkpoint runs/bob_best.pt runs/bob_latest.pt   # bandingkan beberapa checkpoint

Hasil dicetak dan disimpan ke <run-dir>/test_prompts_<checkpoint>_<waktu>.txt dan .json.
Metrik "unik-3gram" = porsi trigram kata yang unik (1.00 = tanpa repetisi, makin kecil makin repetitif).
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

PROMPTS = [
    ("id", "Indonesia adalah negara yang"),
    ("id", "Teknologi komputer berkembang karena"),
    ("id", "Sejarah pendidikan di Indonesia"),
    ("id", "Kecerdasan buatan merupakan teknologi"),
    ("id", "Dalam kehidupan sehari-hari, manusia"),
    ("en", "Artificial intelligence is a technology that"),
    ("en", "The history of computers began when"),
]

DEFAULT_RUN_DIR = "/content/drive/MyDrive/TorchLM-v2/runs"


def here() -> Path:
    return Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=Path(DEFAULT_RUN_DIR))
    p.add_argument("--checkpoint", type=Path, nargs="+", default=None,
                   help="Satu atau beberapa checkpoint. Default: bob_best.pt (atau bob_latest.pt) di --run-dir")
    p.add_argument("--tokenizer", type=Path, default=None, help="Default: path tokenizer di dalam checkpoint")
    p.add_argument("--model-file", type=Path, default=None,
                   help="File yang mendefinisikan Bob dan Config. Default: Bob_fixed_v2_1.py di folder skrip ini")
    p.add_argument("--samples", type=int, default=3, help="Jumlah sampel acak per prompt")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--no-greedy", action="store_true", help="Lewati sampel greedy (top-k 1, tanpa penalti)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=None, help="Folder keluaran. Default: --run-dir")
    return p.parse_args()


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("bob_model", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["bob_model"] = module
    spec.loader.exec_module(module)
    return module


def distinct_ngram(text: str, n: int = 3) -> float:
    words = text.lower().split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 1.0


def pick_checkpoints(args):
    if args.checkpoint:
        return args.checkpoint
    for name in ("bob_best.pt", "bob_latest.pt"):
        if (args.run_dir / name).exists():
            return [args.run_dir / name]
    raise FileNotFoundError(f"Tidak ada bob_best.pt / bob_latest.pt di {args.run_dir}")


def main():
    args = parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    model_file = args.model_file or (here() / "Bob_fixed_v2_1.py")
    if not Path(model_file).exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_file} (pakai --model-file)")
    mod = load_module(Path(model_file))
    out_dir = args.out or args.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    for ckpt_path in pick_checkpoints(args):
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
        if tokenizer.get_vocab_size() != config.vocab_size:
            print(f"PERINGATAN: vocab tokenizer {tokenizer.get_vocab_size()} != vocab model {config.vocab_size}")
        bos_id, eos_id = tokenizer.token_to_id(mod.BOS_TOKEN), tokenizer.token_to_id(mod.EOS_TOKEN)

        header = [
            f"Checkpoint : {ckpt_path}",
            f"Step       : {ckpt.get('step')} | best_val_loss: {ckpt.get('best_val_loss')}",
            f"Model      : {sum(p.numel() for p in model.parameters()):,} parameter | vocab {config.vocab_size} | context {config.max_len}",
            f"Sampling   : temperature {args.temperature} | top-k {args.top_k} | top-p {args.top_p} | "
            f"repetition-penalty {args.repetition_penalty} | seed {args.seed} | {args.samples} sampel/prompt",
            "",
        ]
        lines = list(header)
        records = []
        for lang, prompt in PROMPTS:
            lines.append(f"=== [{lang}] {prompt}")
            runs = []
            if not args.no_greedy:
                runs.append(("greedy", dict(temperature=1.0, top_k=1, top_p=1.0, repetition_penalty=1.0), 0))
            for k in range(args.samples):
                runs.append((f"sampel {k + 1}", dict(temperature=args.temperature, top_k=args.top_k,
                                                      top_p=args.top_p, repetition_penalty=args.repetition_penalty),
                             args.seed + k))
            for label, kw, seed in runs:
                torch.manual_seed(seed)
                text = model.generate(tokenizer, prompt, bos_id, eos_id, args.max_new_tokens, **kw)
                d3 = distinct_ngram(text)
                records.append({"lang": lang, "prompt": prompt, "mode": label, "text": text,
                                "words": len(text.split()), "distinct3": round(d3, 3)})
                lines.append(f"--- {label} | {len(text.split())} kata | unik-3gram {d3:.2f}")
                lines.append(text)
                lines.append("")

        lines.append("=== RINGKASAN (sampel acak, bukan greedy)")
        for lang, name in (("id", "Indonesia"), ("en", "Inggris")):
            rs = [r for r in records if r["lang"] == lang and r["mode"] != "greedy"]
            if rs:
                lines.append(f"{name:10s}: rata-rata unik-3gram {sum(r['distinct3'] for r in rs) / len(rs):.2f} "
                             f"| rata-rata {sum(r['words'] for r in rs) / len(rs):.0f} kata | {len(rs)} sampel")
        report = "\n".join(lines)
        print(report)

        base = f"test_prompts_{Path(ckpt_path).stem}_{stamp}"
        (out_dir / f"{base}.txt").write_text(report + "\n", encoding="utf-8")
        (out_dir / f"{base}.json").write_text(json.dumps(
            {"checkpoint": str(ckpt_path), "step": ckpt.get("step"),
             "settings": {k: getattr(args, k) for k in ("temperature", "top_k", "top_p", "repetition_penalty", "seed", "samples", "max_new_tokens")},
             "results": records}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nTersimpan: {out_dir / (base + '.txt')}\n")


if __name__ == "__main__":
    main()
