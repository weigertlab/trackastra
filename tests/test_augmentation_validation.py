import numpy as np
import pytest


def _augmentation_api():
    pytest.importorskip("kornia")
    from trackastra.data.augmentations import (
        _filter_points,
        _rotate,
        default_augmenter,
    )

    return _filter_points, _rotate, default_augmenter


pytestmark = pytest.mark.train


@pytest.mark.parametrize(
    "coords", [np.zeros(3), np.zeros((2, 4)), np.array([[np.nan, 1]])]
)
def test_default_augmenter_rejects_invalid_coordinates(coords):
    _, _, default_augmenter = _augmentation_api()
    with pytest.raises(ValueError, match="coords"):
        default_augmenter(coords)


def test_rotate_rejects_center_with_wrong_dimension():
    _, _rotate, _ = _augmentation_api()
    with pytest.raises(ValueError, match="center"):
        _rotate(np.zeros((2, 2)), 0.5, center=(0, 0, 0))


def test_rotate_rejects_invalid_axis_pair():
    _, _rotate, _ = _augmentation_api()
    with pytest.raises(ValueError, match="rot_axis"):
        _rotate(np.zeros((2, 2)), 0.5, rot_axis=(0, 2))


def test_filter_points_rejects_mismatched_shape():
    _filter_points, _, _ = _augmentation_api()
    with pytest.raises(ValueError, match="shape"):
        _filter_points(np.zeros((2, 2)), shape=(10,))


def test_filter_points_uses_half_open_bounds():
    _filter_points, _, _ = _augmentation_api()
    points = np.array([[0, 0], [9, 9], [10, 10], [-1, 0]])
    np.testing.assert_array_equal(
        _filter_points(points, shape=(10, 10)),
        [0, 1],
    )
