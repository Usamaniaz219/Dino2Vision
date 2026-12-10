"""End-to-end runs of main.py on tiny random datasets, on CPU, without pretrained weights.

These cover the full path a user takes: data loading, model setup, training,
validation, checkpointing and resuming.
"""
import subprocess
import sys

import torch

from tests.conftest import ROOT

BASE_ARGS = [
    "--backbone", "vit_small_patch14_dinov2",
    "--no-pretrained",
    "--tracker", "none",
    "--batch-size", "2",
    "--workers", "0",
]


def run_main(*args, cwd):
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), *BASE_ARGS, *args],
        cwd=cwd, capture_output=True, text=True, timeout=900,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-3000:]
    return output


def test_classification_trains_two_epochs_then_resumes(tiny_datasets, tmp_path):
    data = tiny_datasets / "classification"
    ckpt = tmp_path / "ckpt"
    common = ["--task", "classification", "--num-classes", "2",
              "--train-dir", str(data / "train"), "--val-dir", str(data / "val"),
              "--ckpt-dir", str(ckpt)]

    # Two epochs: a past bug crashed the run as soon as the second epoch started.
    run_main(*common, "--epochs", "2", cwd=tmp_path)
    assert {p.name for p in ckpt.iterdir()} >= {"epoch_000.pt", "epoch_001.pt", "best.pt"}

    saved = torch.load(ckpt / "epoch_000.pt", map_location="cpu", weights_only=False)
    assert saved["epoch"] == 0 and "model" in saved and "optim" in saved

    # Resume from the first checkpoint and run the remaining epoch.
    out = run_main(*common, "--epochs", "2", "--resume", str(ckpt / "epoch_000.pt"), cwd=tmp_path)
    # Rich wraps long log lines to the terminal width, so compare with whitespace collapsed.
    assert "at epoch 1" in " ".join(out.split())


def test_segmentation_trains_one_epoch(tiny_datasets, tmp_path):
    data = tiny_datasets / "segmentation"
    ckpt = tmp_path / "ckpt"
    run_main("--task", "segmentation", "--num-classes", "3", "--epochs", "1",
             "--train-dir", str(data / "train"), "--val-dir", str(data / "val"),
             "--ckpt-dir", str(ckpt), cwd=tmp_path)
    assert (ckpt / "best.pt").exists()
