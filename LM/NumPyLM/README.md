# Leo NumPy Edition

A standalone NumPy implementation for fresh training of Leo's small Transformer. This directory is separate from `LM/TorchLM` and `LM/TorchLM-v2`.

## Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%cd /content
!git clone https://github.com/Makluk-Gabut/Gabut-Playground.git
%cd /content/Gabut-Playground/LM/NumPyLM
!python -m pip install -r requirements.txt

!python colab_train.py \
  --output-dir /content/drive/MyDrive/NumPyLM/runs \
  --steps 12000 \
  --batch-size 8 \
  --block-size 128
```

`colab_train.py` downloads and cleans Project Gutenberg ebook 100, prepares a 2,000-token tokenizer if needed, and starts fresh NumPy training.

## Smoke test

```bash
python colab_train.py --output-dir runs --steps 2 --batch-size 1 --eval-interval 1 --eval-batches 1
```

NumPy uses CPU. This is an educational implementation and can be significantly slower than PyTorch.

#### This is only a temporary readme so more info will come out but it will probably take longer cus im working on TorchLM-v4 codes
