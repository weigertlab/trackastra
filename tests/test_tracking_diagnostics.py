import networkx as nx
import pytest

from trackastra.tracking.tracking import track_greedy

pytestmark = pytest.mark.core


def test_greedy_tracker_keeps_highest_score_feasible_edge():
    graph = nx.DiGraph()
    graph.add_node("a", t=0)
    graph.add_node("b", t=1)
    graph.add_node("c", t=1)
    graph.add_edge("a", "b", weight=0.9)
    graph.add_edge("a", "c", weight=0.8)

    result = track_greedy(graph, allow_divisions=False, threshold=0.5)

    assert list(result.edges) == [("a", "b")]


def test_greedy_tracker_respects_one_parent_per_target():
    graph = nx.DiGraph()
    graph.add_edges_from(
        [
            ("a", "c", {"weight": 0.8}),
            ("b", "c", {"weight": 0.9}),
        ]
    )

    result = track_greedy(graph, threshold=0.5)

    assert list(result.edges) == [("b", "c")]


def test_greedy_tracker_allows_at_most_two_daughters():
    graph = nx.DiGraph()
    graph.add_edges_from(
        [
            ("a", "b", {"weight": 0.9}),
            ("a", "c", {"weight": 0.8}),
            ("a", "d", {"weight": 0.7}),
        ]
    )

    result = track_greedy(graph, threshold=0.5)

    assert result.out_degree("a") == 2


def test_greedy_tracker_omits_edges_below_threshold():
    graph = nx.DiGraph()
    graph.add_edge("a", "b", weight=0.49)

    result = track_greedy(graph, threshold=0.5)

    assert result.number_of_edges() == 0
