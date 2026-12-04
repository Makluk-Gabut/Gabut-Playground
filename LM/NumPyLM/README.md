# Leo NumPy Edition

Standalone NumPy implementation with a manual Transformer forward pass and backward pass.

## Colab quick start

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

## Smoke test

```bash
!python colab_train.py --output-dir /content/drive/MyDrive/NumPyLM/smoke --steps 2 --batch-size 1 --eval-interval 1 --eval-batches 1
```

## Resume

```bash
!python colab_train.py \
  --output-dir /content/drive/MyDrive/NumPyLM/runs \
  --resume /content/drive/MyDrive/NumPyLM/runs/leo_numpy_latest.npz \
  --steps 12000
```

NumPy runs on CPU; Colab GPU runtime will not accelerate this implementation.
