import numpy as np
import pytest
from tifffile import imwrite

from trackastra.model import Trackastra


pytestmark = pytest.mark.core


def _disk_model():
    model = Trackastra.__new__(Trackastra)
    captured = {}

    def fake_track(imgs, masks, mode, normalize_imgs=True, **kwargs):
        captured["imgs"] = imgs
        captured["masks"] = masks
        captured["mode"] = mode
        return captured

    model.track = fake_track
    return model, captured


def test_track_from_disk_squeezes_single_image_channel(tmp_path):
    imgs = np.arange(3 * 1 * 8 * 8, dtype=np.uint16).reshape(3, 1, 8, 8)
    masks = np.zeros((3, 8, 8), dtype=np.uint16)
    masks[:, 2:4, 2:4] = 1
    image_path = tmp_path / "images.tif"
    mask_path = tmp_path / "masks.tif"
    imwrite(image_path, imgs)
    imwrite(mask_path, masks)

    model, captured = _disk_model()
    result = model.track_from_disk(image_path, mask_path)

    assert result is captured
    np.testing.assert_array_equal(captured["imgs"], imgs[:, 0])
    np.testing.assert_array_equal(captured["masks"], masks)
    assert captured["imgs"].shape == captured["masks"].shape


def test_track_from_disk_rejects_multiple_image_channels(tmp_path):
    imgs = np.zeros((3, 2, 8, 8), dtype=np.uint16)
    masks = np.zeros((3, 8, 8), dtype=np.uint16)
    image_path = tmp_path / "images.tif"
    mask_path = tmp_path / "masks.tif"
    imwrite(image_path, imgs)
    imwrite(mask_path, masks)

    model, _ = _disk_model()
    with pytest.raises(
        RuntimeError, match="currently only supports single channel images"
    ):
        model.track_from_disk(image_path, mask_path)

