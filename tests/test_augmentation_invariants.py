import numpy as np
import pytest



def _augmentation_api():
    pytest.importorskip("kornia")
    from trackastra.data.augmentations import _filter_points, _rotate

    return _filter_points, _rotate

pytestmark = pytest.mark.train


@pytest.mark.parametrize("ndim", [2, 3])
def test_zero_angle_rotation_preserves_coordinates(ndim):
    _, _rotate = _augmentation_api()
    coords = np.arange(4 * ndim, dtype=float).reshape(4, ndim)
    np.testing.assert_allclose(_rotate(coords, 0.0), coords)


@pytest.mark.parametrize("ndim", [2, 3])
def test_rotation_preserves_pairwise_distances(ndim):
    _, _rotate = _augmentation_api()
    coords = np.arange(5 * ndim, dtype=float).reshape(5, ndim)
    rotated = _rotate(coords, 0.37)

    original_distances = np.linalg.norm(
        coords[:, None] - coords[None, :], axis=-1
    )
    rotated_distances = np.linalg.norm(
        rotated[:, None] - rotated[None, :], axis=-1
    )
    np.testing.assert_allclose(rotated_distances, original_distances, atol=1e-10)


def test_filter_points_uses_lower_inclusive_upper_exclusive_bounds():
    _filter_points, _ = _augmentation_api()
    points = np.array([[0, 0], [4, 4], [5, 5], [-1, 2]])
    np.testing.assert_array_equal(_filter_points(points, shape=(5, 5)), [0, 1])
