import numpy as np
import pandas as pd
import pytest

from trackastra.data._check_ctc import _check_ctc

pytestmark = pytest.mark.core


def _inputs(tracks=None, detections=None, masks=None):
    if tracks is None:
        tracks = pd.DataFrame([[1, 0, 1, 0]], columns=list("abcd"))
    if detections is None:
        detections = pd.DataFrame({"segmentation_id": [1, 1], "t": [0, 1]})
    if masks is None:
        masks = np.zeros((2, 8, 8), dtype=np.uint16)
        masks[:, 1:3, 1:3] = 1
    return tracks, detections, masks


def test_ctc_accepts_track_ending_on_final_mask_frame():
    tracks, detections, masks = _inputs()
    _check_ctc(tracks, detections, masks)


def test_ctc_rejects_duplicate_tracklet_ids():
    tracks, detections, masks = _inputs(
        tracks=pd.DataFrame([[1, 0, 1, 0], [1, 0, 1, 0]])
    )
    with pytest.raises(ValueError, match="unique"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_invalid_tracklet_interval():
    tracks, detections, masks = _inputs(tracks=pd.DataFrame([[1, 1, 0, 0]]))
    with pytest.raises(ValueError, match="intervals"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_track_end_outside_mask_time_axis():
    tracks, detections, masks = _inputs(tracks=pd.DataFrame([[1, 0, 2, 0]]))
    with pytest.raises(ValueError, match="within the mask time axis"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_missing_parent():
    tracks, detections, masks = _inputs(tracks=pd.DataFrame([[1, 0, 0, 9]]))
    with pytest.raises(ValueError, match="Parent_ID 9"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_parent_that_does_not_end_before_daughter():
    tracks, detections, masks = _inputs(
        tracks=pd.DataFrame([[1, 0, 1, 0], [2, 1, 1, 1]]),
        detections=pd.DataFrame({"segmentation_id": [1, 2, 2], "t": [0, 1, 1]}),
    )
    with pytest.raises(ValueError, match="Invalid tracklet connection"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_duplicate_detection_ids_within_frame():
    tracks, detections, masks = _inputs(
        detections=pd.DataFrame({"segmentation_id": [1, 1, 1], "t": [0, 0, 1]})
    )
    with pytest.raises(ValueError, match="unique within each time point"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_detections_outside_mask_time_axis():
    tracks, detections, masks = _inputs(
        detections=pd.DataFrame({"segmentation_id": [1, 1], "t": [0, 2]})
    )
    with pytest.raises(ValueError, match="within the mask time axis"):
        _check_ctc(tracks, detections, masks)


def test_ctc_accepts_empty_tracks_and_empty_masks():
    tracks, detections, masks = _inputs(
        tracks=pd.DataFrame(columns=["Cell_ID", "Start", "End", "Parent_ID"]),
        detections=pd.DataFrame(columns=["segmentation_id", "t"]),
        masks=np.zeros((2, 8, 8), dtype=np.uint16),
    )
    _check_ctc(tracks, detections, masks)


def test_ctc_rejects_detections_without_tracklets_on_final_frame():
    tracks, detections, masks = _inputs(
        tracks=pd.DataFrame([[1, 0, 0, 0]]),
        detections=pd.DataFrame({"segmentation_id": [1, 1], "t": [0, 1]}),
    )
    with pytest.raises(ValueError, match="not represented in tracks file"):
        _check_ctc(tracks, detections, masks)



def test_ctc_accepts_empty_time_axis():
    tracks = pd.DataFrame(columns=["Cell_ID", "Start", "End", "Parent_ID"])
    detections = pd.DataFrame(columns=["segmentation_id", "t"])
    masks = np.zeros((0, 8, 8), dtype=np.uint16)

    _check_ctc(tracks, detections, masks)


def test_ctc_rejects_detections_for_empty_time_axis():
    tracks = pd.DataFrame(columns=["Cell_ID", "Start", "End", "Parent_ID"])
    detections = pd.DataFrame({"segmentation_id": [1], "t": [0]})
    masks = np.zeros((0, 8, 8), dtype=np.uint16)

    with pytest.raises(ValueError, match="must be empty when masks have no frames"):
        _check_ctc(tracks, detections, masks)


def test_ctc_rejects_non_numeric_detection_times():
    tracks = pd.DataFrame([[1, 0, 0, 0]])
    detections = pd.DataFrame({"segmentation_id": [1], "t": ["zero"]})
    masks = np.zeros((1, 8, 8), dtype=np.uint16)
    masks[:, 1:3, 1:3] = 1

    with pytest.raises(ValueError, match="must be numeric"):
        _check_ctc(tracks, detections, masks)
