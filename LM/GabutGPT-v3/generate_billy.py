"""
generate_billy.py — tes GabutGPT-v3 (Billy) tanpa data training.

Hanya butuh: Billy.py, tokenizer.json, dan billy_best.pt / billy_latest.pt
(taruh semuanya di folder yang sama, mis. TorchLM-v3).

Contoh:
  python generate_billy.py --prompt "Indonesia adalah"
  python generate_billy.py --ckpt billy_latest.pt --temperature 0.7 --max_new_tokens 300
  python generate_billy.py --interactive
"""
import argparse
import os
import sys

import torch

import Billy as B  # Billy.py; blok training ada di __main__, jadi aman di-import


def load_model(ckpt_path, tokenizer_path):
    tokenizer = B.BPETokenizer(tokenizer_path)
    B.config.vocab_size = tokenizer.vocab_size

    ckpt = torch.load(ckpt_path, map_location=B.config.device, weights_only=True)

    # Pakai arsitektur dari checkpoint supaya pasti cocok
    saved = ckpt.get("config", {})
    for k in ("n_layer", "n_head", "n_embd", "ffn_hidden", "block_size", "qk_norm"):
        if k in saved:
            setattr(B.config, k, saved[k])

    model = B.Billy(B.config).to(B.config.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[OK] {ckpt_path} | step {ckpt['step']} | loss {ckpt.get('loss')} "
          f"| best_val {ckpt.get('best_val_loss')} | device {B.config.device}")
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="default: billy_best.pt, fallback billy_latest.pt")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--prompt", default="Indonesia adalah")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=4)
    ap.add_argument("--interactive", action="store_true", help="mode chat-loop: ketik prompt berkali-kali")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        ckpt = "billy_best.pt" if os.path.exists("billy_best.pt") else "billy_latest.pt"
    for p in (ckpt, args.tokenizer):
        if not os.path.exists(p):
            sys.exit(f"[ERROR] {p} tidak ditemukan (jalankan dari folder TorchLM-v3).")

    if args.seed is not None:
        B.set_seed(args.seed)

    model, tok = load_model(ckpt, args.tokenizer)
    autocast_ctx, _ = B.get_amp_setup(B.config.device)

    def run(prompt):
        B.generate(
            model, tok, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            autocast_ctx=autocast_ctx,
        )

    if not args.interactive:
        run(args.prompt)
        return

    print("Mode interaktif. Ketik prompt, Enter untuk generate. Ketik 'exit' untuk keluar.\n")
    while True:
        try:
            p = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if p.lower() in ("exit", "quit", "q"):
            break
        if p:
            run(p)
            print("-" * 40)


if __name__ == "__main__":
    main()
