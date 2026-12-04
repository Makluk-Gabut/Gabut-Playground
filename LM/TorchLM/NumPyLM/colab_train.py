"""Colab-friendly Shakespeare downloader and NumPy Leo training launcher.

Run from the NumPyLM directory after installing requirements:
  python colab_train.py --output-dir /content/drive/MyDrive/TorchLM-v1-NumPy/runs

The script downloads Project Gutenberg's Complete Works of Shakespeare,
trims the standard Gutenberg header/footer when present, prepares a tokenizer
if none is supplied, then starts fresh NumPy training. Resume explicitly with
--resume; existing checkpoints are never loaded automatically.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"


def download_text(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "TorchLM-NumPyLM/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode("utf-8-sig", errors="replace")
    start_markers = ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK")
    end_markers = ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK")
    for marker in start_markers:
        pos = text.find(marker)
        if pos >= 0:
            line_end = text.find("\n", pos)
            text = text[line_end + 1:] if line_end >= 0 else text[pos:]
            break
    for marker in end_markers:
        pos = text.find(marker)
        if pos >= 0:
            text = text[:pos]
            break
    destination.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"Downloaded and cleaned corpus: {destination} ({destination.stat().st_size:,} bytes)")


def main():
    p = argparse.ArgumentParser(description="Download Shakespeare and launch NumPy Leo training in Colab.")
    p.add_argument("--output-dir", type=Path, default=Path("runs"), help="Persistent output directory; use a mounted Drive path in Colab")
    p.add_argument("--corpus", type=Path)
    p.add_argument("--corpus-url", default=GUTENBERG_URL)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--resume", type=Path)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus.resolve() if args.corpus else out / "shakespeare_complete_works.txt"
    if not corpus.exists():
        download_text(args.corpus_url, corpus)
    else:
        print(f"Using existing corpus: {corpus}")

    tokenizer = args.tokenizer.resolve() if args.tokenizer else out / "nanolm_bpe_2k.json"
    train_script = here / "Leo_numpy.py"
    if not train_script.is_file():
        raise SystemExit(f"Training script not found: {train_script}")
    common = [sys.executable, str(train_script), "--data", str(corpus), "--tokenizer", str(tokenizer),
              "--steps", str(args.steps), "--batch-size", str(args.batch_size),
              "--block-size", str(args.block_size), "--eval-interval", str(args.eval_interval),
              "--eval-batches", str(args.eval_batches), "--learning-rate", str(args.learning_rate),
              "--checkpoint", str(out / "leo_numpy_latest.npz"),
              "--best-checkpoint", str(out / "leo_numpy_best.npz"),
              "--log-csv", str(out / "leo_numpy_training.csv"), "--seed", str(args.seed)]
    if args.resume:
        common += ["--resume", str(args.resume.resolve())]
    elif not tokenizer.exists():
        subprocess.run([sys.executable, str(train_script), "--data", str(corpus),
                        "--tokenizer", str(tokenizer), "--prepare-tokenizer"], check=True)
    subprocess.run(common, check=True, cwd=here)


if __name__ == "__main__":
    main()
