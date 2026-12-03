import numpy as np
import pytest

from trackastra.model.model_api import Trackastra

pytestmark = pytest.mark.core


def _model():
    return Trackastra.__new__(Trackastra)


@pytest.mark.parametrize("shape", [(8, 8), (2, 3, 4, 5, 6)])
def test_track_rejects_unsupported_image_dimensions(shape):
    model = _model()
    imgs = np.zeros(shape, dtype=np.float32)
    masks = np.zeros(shape, dtype=np.uint16)

    with pytest.raises(ValueError, match="shape"):
        model.track(imgs, masks)


def test_track_rejects_mismatched_shapes_before_model_access():
    model = _model()
    imgs = np.zeros((2, 8, 8), dtype=np.float32)
    masks = np.zeros((2, 9, 8), dtype=np.uint16)

    with pytest.raises(ValueError, match="must match"):
        model.track(imgs, masks)


def test_track_rejects_float_instance_masks():
    model = _model()
    imgs = np.zeros((2, 8, 8), dtype=np.float32)
    masks = np.zeros((2, 8, 8), dtype=np.float32)

    with pytest.raises(TypeError, match="integer dtype"):
        model.track(imgs, masks)



def test_track_rejects_empty_time_axis():
    model = _model()
    imgs = np.zeros((0, 8, 8), dtype=np.float32)
    masks = np.zeros((0, 8, 8), dtype=np.uint16)

    with pytest.raises(ValueError, match="at least one time point"):
        model.track(imgs, masks)


def test_track_rejects_empty_spatial_axis():
    model = _model()
    imgs = np.zeros((2, 0, 8), dtype=np.float32)
    masks = np.zeros((2, 0, 8), dtype=np.uint16)

    with pytest.raises(ValueError, match="non-empty spatial dimensions"):
        model.track(imgs, masks)
