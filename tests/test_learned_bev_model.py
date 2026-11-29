"""Phase 4 step 4 (D-052): model shapes and the masked losses. Written with the code (small, structural)."""

import pytest

torch = pytest.importorskip("torch")

from perception.model import PillarUNet
from perception.train import bev_loss, masked_dice


def test_unet_maps_the_grid_to_two_logit_channels():
    m = PillarUNet().eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 7, 160, 96))
    assert y.shape == (2, 2, 160, 96)
    assert torch.allclose(torch.sigmoid(y).mean(), torch.tensor(0.018), atol=0.01)  # starts near the object prior


def test_masked_dice_ignores_masked_cells():
    t = torch.zeros(1, 2, 4, 4)
    t[0, 0, :2, :2] = 1
    logits = torch.full((1, 2, 4, 4), -20.0)
    logits[0, 0, :2, :2] = 20.0
    ign = torch.zeros_like(t)
    base = masked_dice(logits, t, ign)
    logits[0, 0, 3, 3] = 20.0  # a confident blob ...
    assert masked_dice(logits, t, ign) > base  # ... is a false positive
    ign[0, 0, 3, 3] = 1  # ... unless it sits on an occluded (ignored) object
    assert masked_dice(logits, t, ign) == pytest.approx(base.item(), abs=1e-6)
    assert torch.isfinite(bev_loss(logits, t, ign))
