import networkx as nx
import numpy as np
import pytest

from trackastra.tracking.tracking import build_graph, track_greedy

pytestmark = pytest.mark.core


def test_track_greedy_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="threshold"):
        track_greedy(nx.DiGraph(), threshold=1.1)


@pytest.mark.parametrize(
    "score", [float("nan"), float("inf"), -0.1, 1.1, "invalid", True]
)
def test_track_greedy_rejects_invalid_edge_scores(score):
    graph = nx.DiGraph()
    graph.add_edge(1, 2, weight=score)

    with pytest.raises(ValueError, match="score must be finite"):
        track_greedy(graph)


def test_track_greedy_rejects_missing_score_attribute():
    graph = nx.DiGraph()
    graph.add_edge(1, 2)

    with pytest.raises(ValueError, match="missing score attribute"):
        track_greedy(graph)


def test_build_graph_rejects_zero_max_distance_for_distance_weights():
    nodes = [
        {"id": 1, "time": 0, "label": 1, "coords": (0.0, 0.0)},
        {"id": 2, "time": 1, "label": 1, "coords": (0.0, 0.0)},
    ]

    with pytest.raises(ValueError, match="max_distance"):
        build_graph(nodes, use_distance=True, max_distance=0)


def test_build_graph_rejects_non_positive_delta_t():
    with pytest.raises(ValueError, match="delta_t"):
        build_graph([], delta_t=0)


def test_build_graph_accepts_numpy_integer_parameters():
    graph = build_graph([], delta_t=np.int64(1), max_neighbors=np.int64(2))

    assert graph.number_of_nodes() == 0


@pytest.mark.parametrize("threshold", ["invalid", True, float("nan")])
def test_track_greedy_rejects_non_numeric_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        track_greedy(nx.DiGraph(), threshold=threshold)
