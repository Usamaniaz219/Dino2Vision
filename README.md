# Dino2Vision

[![CI](https://github.com/Usamaniaz219/Dino2Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Usamaniaz219/Dino2Vision/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.x-FFD21E)](https://github.com/huggingface/pytorch-image-models)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Fine-tune [DINOv2](https://github.com/facebookresearch/dinov2) vision transformers for **image classification** or **semantic segmentation** from one command line.

Pick a DINOv2 backbone from `timm`, choose how much of it to train (just the head, the last few blocks, or everything), and track the run in Weights & Biases, TensorBoard or MLflow.

## Features

- **Two tasks:** image classification and semantic segmentation, each with its own head on a shared DINOv2 backbone.
- **Three fine-tuning strategies:** `linear` (train the head only), `partial` (also unfreeze the last N transformer blocks), and `full`.
- **Any DINOv2 size from `timm`:** small, base, large and giant.
- **Experiment tracking:** Weights & Biases, TensorBoard, MLflow, or none.
- **Training conveniences:** AdamW with weight-decay parameter groups, gradient clipping, early stopping, per-epoch checkpoints and a `best.pt` by validation accuracy.

## Supported backbones

| Backbone | Parameters |
| --- | --- |
| `vit_small_patch14_dinov2` | 21M |
| `vit_base_patch14_dinov2` (default) | 86M |
| `vit_large_patch14_dinov2` | 300M |
| `vit_giant_patch14_dinov2` | 1.1B |

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Usamaniaz219/Dino2Vision.git
cd Dino2Vision

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

For a specific CUDA or CPU-only PyTorch build, install `torch` and `torchvision` first by following the [PyTorch install guide](https://pytorch.org/get-started/locally/), then run the command above.

## Dataset layout

**Classification** uses torchvision's `ImageFolder` layout, with one folder per class:

```
data/
├── train/
│   ├── cat/  img001.jpg, img002.jpg, …
│   └── dog/  img101.jpg, …
└── val/
    ├── cat/  …
    └── dog/  …
```

**Segmentation** expects an `images/` and a `masks/` folder in both `train` and `val`. Each mask has the image's name plus `--mask-suffix` (default `_mask.png`):

```
data/
├── train/
│   ├── images/  scene01.jpg, scene02.png, …
│   └── masks/   scene01_mask.png, scene02_mask.png, …
└── val/
    ├── images/  …
    └── masks/   …
```

Masks should be single-channel images whose pixel values are class IDs (`0` to `num_classes - 1`). Images can be `.png`, `.jpg` or `.jpeg`.

## Quick start

**Classification:**

```bash
python main.py \
    --task classification \
    --num-classes 2 \
    --train-dir ./data/train \
    --val-dir ./data/val \
    --epochs 20 \
    --batch-size 16
```

**Segmentation:**

```bash
python main.py \
    --task segmentation \
    --num-classes 5 \
    --train-dir ./data/train \
    --val-dir ./data/val \
    --mask-suffix "_mask.png" \
    --epochs 50 \
    --batch-size 8
```

### More examples

```bash
# Smaller, faster backbone
python main.py --train-dir ./data/train --val-dir ./data/val \
    --backbone vit_small_patch14_dinov2 --batch-size 32

# Larger backbone with a lower learning rate
python main.py --train-dir ./data/train --val-dir ./data/val \
    --backbone vit_large_patch14_dinov2 --batch-size 4 --lr 5e-5

# Train only the head
python main.py --train-dir ./data/train --val-dir ./data/val \
    --fine-tune-strategy linear

# Unfreeze the last 2 transformer blocks
python main.py --train-dir ./data/train --val-dir ./data/val \
    --fine-tune-strategy partial --unfreeze-blocks 2
```

## Command-line options

| Option | Description | Default |
| --- | --- | --- |
| `--train-dir` | Training data folder | **required** |
| `--val-dir` | Validation data folder | **required** |
| `--task` | `classification` or `segmentation` | `classification` |
| `--num-classes` | Number of classes | `2` |
| `--backbone` | `timm` DINOv2 model name | `vit_base_patch14_dinov2` |
| `--pretrained` / `--no-pretrained` | Load pretrained DINOv2 weights | pretrained |
| `--fine-tune-strategy` | `linear`, `partial` or `full` | `partial` |
| `--unfreeze-blocks` | Blocks to unfreeze with `partial` | `4` |
| `--epochs` | Training epochs | `20` |
| `--batch-size` | Batch size | `2` |
| `--lr` | Learning rate (AdamW) | `1e-4` |
| `--weight-decay` | Weight decay | `0.05` |
| `--grad-clip` | Gradient-norm clipping | `1.0` |
| `--early-stop` | Epochs without improvement before stopping | `10` |
| `--mask-suffix` | Mask filename suffix (segmentation) | `_mask.png` |
| `--ckpt-dir` | Checkpoint folder | `./checkpoints` |
| `--resume` | Checkpoint to resume from | none |
| `--tracker` | `wandb`, `tensorboard`, `mlflow` or `none` | `wandb` |
| `--experiment-name` | Run name for the tracker | `dinov2-training` |
| `--log-dir` | TensorBoard log folder | `./logs` |
| `--workers` | Data-loader workers | `1` |
| `--seed` | Random seed | `42` |

Run `python main.py --help` for the full list.

## Experiment tracking

Each epoch logs training and validation loss and accuracy plus the learning rate. Per-batch loss and accuracy are also logged during training. Checkpoints are uploaded as artifacts where the tracker supports it.

```bash
# Weights & Biases (run `wandb login` once first)
python main.py --train-dir ./data/train --val-dir ./data/val --tracker wandb

# TensorBoard
python main.py --train-dir ./data/train --val-dir ./data/val --tracker tensorboard
tensorboard --logdir ./logs

# MLflow
python main.py --train-dir ./data/train --val-dir ./data/val --tracker mlflow

# No tracking
python main.py --train-dir ./data/train --val-dir ./data/val --tracker none
```

## Outputs

- `checkpoints/epoch_XXX.pt`: model, optimizer and config after each epoch
- `checkpoints/best.pt`: model weights with the best validation accuracy

## Project structure

```
├── main.py                 # CLI entry point
├── config/training.py      # TrainConfig dataclass
├── data/
│   ├── datasets.py         # Segmentation dataset (image/mask pairs)
│   ├── transforms.py       # Albumentations pipelines
│   └── collate.py          # Batch collation
├── models/
│   ├── backbone.py         # Backbone loading and fine-tuning strategies
│   ├── classifier.py       # DINOv2 backbone wrapper and classification head
│   └── segmentation.py     # Segmentation head
├── training/
│   ├── trainer.py          # One training epoch
│   ├── evaluator.py        # Validation
│   └── utils.py
├── tracking/tracker.py     # W&B / TensorBoard / MLflow wrapper
├── utils/
│   ├── helpers.py          # Data loaders, model setup, epoch loop
│   └── logging.py
└── tests/                  # Pytest suite (CPU, no weight downloads)
```

## Tests

```bash
pip install pytest
pytest -v
```

The tests run on CPU with a randomly initialised `vit_small_patch14_dinov2`, so they need no GPU and download no weights. Unit tests check model output shapes and the three fine-tuning strategies. End-to-end tests run `main.py` on tiny generated datasets: classification for two epochs and then a resume, and segmentation for one epoch, with checkpoints checked after each run.

## Extending

- **New task:** add a head in `models/` and wire it into `setup_model` in `utils/helpers.py`.
- **New dataset format:** add a dataset class in `data/datasets.py`.
- **New augmentations:** edit `data/transforms.py`.

Bug reports and feature requests are welcome in [GitHub Issues](https://github.com/Usamaniaz219/Dino2Vision/issues).

## Acknowledgments

- [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI Research
- [timm](https://github.com/huggingface/pytorch-image-models) by Ross Wightman and Hugging Face
- [Albumentations](https://albumentations.ai/)

Pretrained DINOv2 weights have their own license. Check it before commercial use.

## License

Released under the [MIT License](LICENSE).
