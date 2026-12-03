from pathlib import Path

import numpy as np
import pytest
import tifffile

from trackastra.data.utils import load_tiff_timeseries

pytestmark = pytest.mark.core


def _write_frames(folder: Path, frames):
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        tifffile.imwrite(folder / f"frame_{index:04d}.tif", frame)


def test_load_tiff_timeseries_preserves_integer_labels(tmp_path):
    frames = [
        np.array([[0, 1, 1000], [2, 0, 3]], dtype=np.uint16),
        np.array([[0, 4, 2000], [5, 0, 6]], dtype=np.uint16),
    ]
    _write_frames(tmp_path, frames)

    result = load_tiff_timeseries(tmp_path)

    assert result.dtype == np.uint16
    np.testing.assert_array_equal(result, np.stack(frames))


def test_load_tiff_timeseries_applies_temporal_and_spatial_downscale(tmp_path):
    frames = [
        np.arange(6 * 9, dtype=np.uint16).reshape(6, 9) + 100 * t
        for t in range(4)
    ]
    _write_frames(tmp_path, frames)

    result = load_tiff_timeseries(tmp_path, downscale=(2, 2, 3))

    expected = np.stack([frames[0][::2, ::3], frames[2][::2, ::3]])
    np.testing.assert_array_equal(result, expected)


def test_load_tiff_timeseries_rejects_empty_selection(tmp_path):
    with pytest.raises(ValueError, match="No TIFF frames selected"):
        load_tiff_timeseries(tmp_path)


def test_load_tiff_timeseries_rejects_inconsistent_frame_shapes(tmp_path):
    _write_frames(
        tmp_path,
        [
            np.zeros((4, 5), dtype=np.uint16),
            np.zeros((5, 5), dtype=np.uint16),
        ],
    )

    with pytest.raises(ValueError, match="Inconsistent TIFF frame shape"):
        load_tiff_timeseries(tmp_path)


@pytest.mark.parametrize(
    "downscale", [(2,), (1, 2), (1, 2, 0), (1, -1, 1)]
)
def test_load_tiff_timeseries_rejects_invalid_downscale(tmp_path, downscale):
    _write_frames(tmp_path, [np.zeros((4, 5), dtype=np.uint16)])

    with pytest.raises(ValueError, match="downscale"):
        load_tiff_timeseries(tmp_path, downscale=downscale)


def test_load_tiff_timeseries_rejects_invalid_frame_range(tmp_path):
    with pytest.raises(ValueError, match="start_frame"):
        load_tiff_timeseries(tmp_path, start_frame=-1)

    with pytest.raises(ValueError, match="end_frame"):
        load_tiff_timeseries(tmp_path, start_frame=2, end_frame=1)



@pytest.mark.parametrize("start_frame", [1.5, True, "1"])
def test_load_tiff_timeseries_rejects_non_integer_start_frame(tmp_path, start_frame):
    _write_frames(tmp_path, [np.zeros((4, 5), dtype=np.uint16)])
    with pytest.raises(ValueError, match="start_frame"):
        load_tiff_timeseries(tmp_path, start_frame=start_frame)


@pytest.mark.parametrize("end_frame", [1.5, True, "1"])
def test_load_tiff_timeseries_rejects_non_integer_end_frame(tmp_path, end_frame):
    _write_frames(tmp_path, [np.zeros((4, 5), dtype=np.uint16)])
    with pytest.raises(ValueError, match="end_frame"):
        load_tiff_timeseries(tmp_path, end_frame=end_frame)


@pytest.mark.parametrize("downscale", [(True, 1, 1), (1, 1.5, 1), (1, "2", 1)])
def test_load_tiff_timeseries_rejects_non_integer_downscale(tmp_path, downscale):
    _write_frames(tmp_path, [np.zeros((4, 5), dtype=np.uint16)])
    with pytest.raises(ValueError, match="downscale"):
        load_tiff_timeseries(tmp_path, downscale=downscale)
