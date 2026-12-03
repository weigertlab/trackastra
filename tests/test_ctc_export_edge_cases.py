import networkx as nx
import numpy as np
import pandas as pd
import pytest

from trackastra.tracking.utils import (
    _check_ctc_df,
    graph_to_ctc,
    graph_to_napari_tracks,
)

pytestmark = pytest.mark.core


def test_check_ctc_df_accepts_empty_graph_and_empty_masks():
    masks = np.zeros((2, 8, 8), dtype=np.uint16)
    tracks = pd.DataFrame(columns=["label", "t1", "t2", "parent"])

    assert _check_ctc_df(tracks, masks)


def test_check_ctc_df_rejects_nonzero_masks_for_empty_graph():
    masks = np.zeros((1, 8, 8), dtype=np.uint16)
    masks[0, 1:3, 1:3] = 4
    tracks = pd.DataFrame(columns=["label", "t1", "t2", "parent"])

    assert not _check_ctc_df(tracks, masks)


def test_graph_to_napari_tracks_empty_graph_has_stable_shape():
    tracks, parents, properties = graph_to_napari_tracks(nx.DiGraph())

    assert tracks.shape == (0,)
    assert parents == {}
    assert properties == {}



def test_check_ctc_df_rejects_empty_mask_time_axis():
    tracks = pd.DataFrame([{"label": 1, "t1": 0, "t2": 0, "parent": 0}])
    masks = np.zeros((0, 8, 8), dtype=np.uint16)

    assert not _check_ctc_df(tracks, masks)


def test_check_ctc_df_rejects_out_of_range_track_frames():
    tracks = pd.DataFrame([{"label": 1, "t1": 0, "t2": 2, "parent": 0}])
    masks = np.zeros((2, 8, 8), dtype=np.uint16)

    assert not _check_ctc_df(tracks, masks)



def test_graph_to_ctc_accepts_empty_graph_with_background_masks():
    masks = np.zeros((2, 8, 8), dtype=np.uint16)

    tracks, tracked_masks = graph_to_ctc(nx.DiGraph(), masks)

    assert tracks.empty
    np.testing.assert_array_equal(tracked_masks, masks)
