"""Tests for graph candidate generation and path evidence."""

from __future__ import annotations

import pytest


def test_candidates_are_indirectly_connected(graph):
    candidates = graph.candidates("s003")
    ids = {candidate.song_id for candidate in candidates}

    assert "s003" not in ids
    assert "s004" in ids       # shared producer
    assert "s010" in ids       # collaborator bridge
    assert "s013" in ids       # collaborator bridge
    assert "s005" in ids       # shared genre
    assert len(ids) >= 8


def test_graph_scores_are_bounded(graph):
    for candidate in graph.candidates("s003"):
        assert 0.0 <= candidate.graph_score <= 1.0
        assert candidate.paths
        for path in candidate.paths:
            assert 0.0 <= path.strength <= 1.0
            assert path.nodes[0].startswith("song:s003")
            assert path.nodes[-1].startswith("song:")


def test_shared_producer_path_is_explainable(graph):
    candidate = graph.candidate_map("s003")["s004"]
    path = candidate.paths[0]
    assert path.node_types == ("song", "producer", "song")
    assert "p01" in path.nodes[1]
    assert "Kai Sato" in path.labels


def test_collaborator_path_is_explainable(graph):
    candidate = graph.candidate_map("s003")["s010"]
    path_types = {path.node_types for path in candidate.paths}
    assert ("song", "artist", "artist", "song") in path_types


def test_same_album_is_stronger_than_shared_genre(graph):
    candidates = graph.candidate_map("s003")
    assert candidates["s001"].graph_score > candidates["s005"].graph_score
    assert candidates["s001"].graph_score == pytest.approx(1.0)


def test_unknown_seed_raises(graph):
    with pytest.raises(KeyError):
        graph.candidates("does-not-exist")
