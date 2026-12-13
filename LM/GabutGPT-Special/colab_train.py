"""Colab Shakespeare downloader and NumPy Leo launcher."""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "GabutGPT-Special/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode("utf-8-sig", errors="replace")

    for marker in ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK"):
        pos = text.find(marker)
        if pos >= 0:
            end = text.find("\n", pos)
            text = text[end + 1:] if end >= 0 else text[pos:]
            break

    for marker in ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK"):
        pos = text.find(marker)
        if pos >= 0:
            text = text[:pos]
            break

    destination.write_text(text.strip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Download Shakespeare and train Leo with NumPy")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--corpus-url", default=URL)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    corpus = args.corpus.resolve() if args.corpus else out / "shakespeare_complete_works.txt"
    if not corpus.exists():
        download(args.corpus_url, corpus)

    tokenizer = args.tokenizer.resolve() if args.tokenizer else out / "shakespeare_bpe_2k.json"
    if not tokenizer.exists():
        subprocess.run([
            sys.executable, str(here / "Leo_numpy.py"),
            "--data", str(corpus), "--tokenizer", str(tokenizer),
            "--prepare-tokenizer", "--vocab-size", "2000",
        ], check=True, cwd=here)

    command = [
        sys.executable, str(here / "Leo_numpy.py"),
        "--data", str(corpus),
        "--tokenizer", str(tokenizer),
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--block-size", str(args.block_size),
        "--eval-interval", str(args.eval_interval),
        "--eval-batches", str(args.eval_batches),
        "--learning-rate", str(args.learning_rate),
        "--weight-decay", str(args.weight_decay),
        "--output-dir", str(out),
        "--seed", str(args.seed),
    ]
    if args.resume:
        command += ["--resume", str(args.resume.resolve())]

    subprocess.run(command, check=True, cwd=here)


if __name__ == "__main__":
    main()
