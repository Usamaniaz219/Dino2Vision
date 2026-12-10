"""Fast model checks on a small, randomly initialised backbone (no weight download)."""
import pytest
import timm
import torch

from models.backbone import apply_fine_tune_strategy, get_trainable_parameters
from models.classifier import DinoClassifier, create_dino_classifier
from models.segmentation import DinoV2SegHead, create_dino_segmentation

IMG = 56  # 4x4 patches of 14px keeps CPU tests fast


def small_backbone():
    return timm.create_model(
        "vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=IMG
    )


def test_classifier_outputs_one_logit_per_class():
    model = DinoClassifier(small_backbone(), num_classes=4).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, IMG, IMG))
    assert logits.shape == (2, 4)


def test_segmentation_outputs_full_resolution_mask_logits():
    model = DinoV2SegHead(small_backbone(), num_classes=3).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, IMG, IMG))
    assert logits.shape == (2, 3, IMG, IMG)


def test_linear_strategy_freezes_the_whole_backbone():
    backbone = small_backbone()
    assert apply_fine_tune_strategy(backbone, "linear") == 0
    assert get_trainable_parameters(backbone) == 0


def test_full_strategy_trains_everything():
    backbone = small_backbone()
    total = sum(p.numel() for p in backbone.parameters())
    assert apply_fine_tune_strategy(backbone, "full") == total


def test_partial_strategy_unfreezes_only_the_last_blocks():
    backbone = small_backbone()
    apply_fine_tune_strategy(backbone, "partial", unfreeze_blocks=2)

    for block in backbone.blocks[-2:]:
        assert all(p.requires_grad for p in block.parameters())
    assert not backbone.blocks[0].attn.qkv.weight.requires_grad
    assert not backbone.blocks[0].mlp.fc1.weight.requires_grad
    assert not backbone.patch_embed.proj.weight.requires_grad


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        apply_fine_tune_strategy(small_backbone(), "everything")


def test_backward_pass_reaches_the_head_when_backbone_is_frozen():
    model = DinoClassifier(small_backbone(), num_classes=2)
    apply_fine_tune_strategy(model.backbone.backbone, "linear")
    loss = model(torch.randn(2, 3, IMG, IMG)).sum()
    loss.backward()
    assert model.head.weight.grad is not None


def test_factory_functions_build_working_models():
    x = torch.randn(1, 3, 518, 518)  # the factories use the backbone's default 518px input
    with torch.no_grad():
        cls = create_dino_classifier("vit_small_patch14_dinov2", num_classes=2, pretrained=False).eval()
        assert cls(x).shape == (1, 2)
        seg = create_dino_segmentation("vit_small_patch14_dinov2", num_classes=3, pretrained=False).eval()
        assert seg(x).shape == (1, 3, 518, 518)
