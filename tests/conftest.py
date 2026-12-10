import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tiny_datasets(tmp_path_factory):
    """Random 64x64 images in the README's classification and segmentation layouts."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)

    def image():
        return Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))

    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            folder = root / "classification" / split / cls
            folder.mkdir(parents=True)
            for i in range(2):
                image().save(folder / f"{cls}{i}.png")

        images = root / "segmentation" / split / "images"
        masks = root / "segmentation" / split / "masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        for i in range(2):
            image().save(images / f"scene{i}.png")
            mask = rng.integers(0, 3, (64, 64), dtype=np.uint8)  # class IDs 0..2
            Image.fromarray(mask).save(masks / f"scene{i}_mask.png")
    return root
