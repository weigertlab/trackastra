import pytest

from trackastra.tracking.track_graph import TrackGraph

pytestmark = pytest.mark.core


def test_track_graph_add_weighted_edges_from_updates_edges_and_metadata():
    graph = TrackGraph(frame_attribute="t")
    graph.add_nodes_from([(1, {"t": 0}), (2, {"t": 1})])

    graph.add_weighted_edges_from([(1, 2, 0.8)])

    assert list(graph.edges(data="weight")) == [(1, 2, 0.8)]
    assert graph.nodes_by_frame(0) == [1]


def test_track_graph_remove_edges_from_invalidates_graph_state():
    graph = TrackGraph(frame_attribute="t")
    graph.add_node(1, t=0)
    graph.add_node(2, t=1)
    assert graph.get_frames() == (0, 2)

    graph.add_weighted_edges_from([(2, 1, 0.8)])
    with pytest.raises(ValueError, match="does not point forwards"):
        graph.get_frames()

    graph.remove_edges_from([(2, 1)])

    assert not graph.has_edge(2, 1)
    assert graph.get_frames() == (0, 2)


def test_track_graph_rejects_missing_frame_attribute():
    graph = TrackGraph(frame_attribute="t")
    graph.add_node(1)

    with pytest.raises(ValueError, match="missing frame attribute"):
        graph.get_frames()


def test_track_graph_rejects_non_forward_edges():
    graph = TrackGraph(frame_attribute="t")
    graph.add_node(1, t=1)
    graph.add_node(2, t=1)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError, match="does not point forwards"):
        graph.get_frames()
