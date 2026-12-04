"""Colab Shakespeare downloader and NumPy Leo launcher."""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/cache/epub/100/pg100.txt"


def download(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "NumPyLM/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode("utf-8-sig", errors="replace")
    for marker in ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK"):
        pos = text.find(marker)
        if pos >= 0:
            line_end = text.find("\n", pos)
            text = text[line_end + 1:] if line_end >= 0 else text[pos:]
            break
    for marker in ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK"):
        pos = text.find(marker)
        if pos >= 0:
            text = text[:pos]
            break
    destination.write_text(text.strip() + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("runs"))
    p.add_argument("--corpus", type=Path)
    p.add_argument("--corpus-url", default=URL)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus.resolve() if args.corpus else out / "shakespeare_complete_works.txt"
    if not corpus.exists():
        download(args.corpus_url, corpus)
    tokenizer = args.tokenizer.resolve() if args.tokenizer else out / "nanolm_bpe_2k.json"
    common = [sys.executable, str(here / "Leo_numpy.py"), "--data", str(corpus), "--tokenizer", str(tokenizer),
              "--steps", str(args.steps), "--batch-size", str(args.batch_size), "--block-size", str(args.block_size),
              "--eval-interval", str(args.eval_interval), "--eval-batches", str(args.eval_batches),
              "--learning-rate", str(args.learning_rate), "--checkpoint", str(out / "leo_numpy_latest.npz"),
              "--best-checkpoint", str(out / "leo_numpy_best.npz"), "--log-csv", str(out / "leo_numpy_training.csv"),
              "--seed", str(args.seed)]
    if not tokenizer.exists():
        subprocess.run([sys.executable, str(here / "Leo_numpy.py"), "--data", str(corpus),
                        "--tokenizer", str(tokenizer), "--prepare-tokenizer"], check=True)
    subprocess.run(common, check=True, cwd=here)


if __name__ == "__main__":
    main()
