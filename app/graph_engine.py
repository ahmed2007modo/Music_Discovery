"""NetworkX graph of the music ecosystem and graph-based candidate discovery."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from app.config import SETTINGS, Settings
from app.models import MusicCatalog

SONG = "song"
ARTIST = "artist"
ALBUM = "album"
GENRE = "genre"
PRODUCER = "producer"
LABEL = "label"


@dataclass(frozen=True)
class GraphPath:
    """A semantic path from the seed song to a candidate song."""

    nodes: tuple[str, ...]
    node_types: tuple[str, ...]
    labels: tuple[str, ...]
    relations: tuple[str, ...]
    strength: float


@dataclass
class Candidate:
    song_id: str
    graph_score: float
    paths: list[GraphPath] = field(default_factory=list)


class GraphEngine:
    """Builds the typed music graph and exposes explainable candidates.

    Paths intentionally stop when they reach another song node. This limits
    discovery to meaningful patterns:
      song -> entity -> song                 (shared artist/album/genre/producer)
      song -> artist -> artist -> song       (collaborator bridge)
      song -> artist -> label -> artist -> song  (label roster)
    """

    def __init__(self, catalog: MusicCatalog, settings: Settings = SETTINGS):
        self.catalog = catalog
        self.settings = settings
        self.graph = nx.Graph()
        self._candidate_cache: dict[str, list[Candidate]] = {}
        self._build()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @staticmethod
    def _node_id(node_type: str, entity_id: str) -> str:
        return f"{node_type}:{entity_id}"

    def _add_node(self, node_type: str, entity_id: str, name: str) -> str:
        node_id = self._node_id(node_type, entity_id)
        self.graph.add_node(
            node_id,
            node_type=node_type,
            entity_id=entity_id,
            name=name,
        )
        return node_id

    def _add_edge(self, source: str, target: str, relation: str) -> None:
        if source != target:
            self.graph.add_edge(source, target, relation=relation)

    def _build(self) -> None:
        for label in self.catalog.labels.values():
            self._add_node(LABEL, label.label_id, label.name)

        for genre in self.catalog.genres.values():
            self._add_node(GENRE, genre.genre_id, genre.name)

        for producer in self.catalog.producers.values():
            self._add_node(PRODUCER, producer.producer_id, producer.name)

        for artist in self.catalog.artists.values():
            artist_node = self._add_node(ARTIST, artist.artist_id, artist.name)
            label_node = self._node_id(LABEL, artist.label_id)
            self._add_edge(artist_node, label_node, "signed_to")

        for album in self.catalog.albums.values():
            self._add_node(ALBUM, album.album_id, album.title)

        for song in self.catalog.songs.values():
            song_node = self._add_node(SONG, song.song_id, song.title)

            artist_node = self._node_id(ARTIST, song.artist_id)
            self._add_edge(song_node, artist_node, "performed_by")

            album_node = self._node_id(ALBUM, song.album_id)
            self._add_edge(song_node, album_node, "belongs_to_album")

            for genre_id in song.genre_ids:
                genre_node = self._node_id(GENRE, genre_id)
                self._add_edge(song_node, genre_node, "has_genre")

            for producer_id in song.producer_ids:
                producer_node = self._node_id(PRODUCER, producer_id)
                self._add_edge(song_node, producer_node, "produced_by")

        added_collaborations: set[tuple[str, str]] = set()
        for artist in self.catalog.artists.values():
            for collaborator_id in artist.collaborator_ids:
                pair = tuple(sorted((artist.artist_id, collaborator_id)))
                if pair in added_collaborations:
                    continue
                added_collaborations.add(pair)
                first = self._node_id(ARTIST, artist.artist_id)
                second = self._node_id(ARTIST, collaborator_id)
                self._add_edge(first, second, "collaborated_with")

    # ------------------------------------------------------------------
    # Path discovery
    # ------------------------------------------------------------------
    def _node_type(self, node_id: str) -> str:
        return self.graph.nodes[node_id]["node_type"]

    def _label(self, node_id: str) -> str:
        return self.graph.nodes[node_id]["name"]

    def _path_strength(self, node_types: tuple[str, ...]) -> float:
        entity_types = node_types[1:-1]
        key = ">".join(entity_types)
        return self.settings.path_strengths.get(key, 0.15)

    def _collect_paths(self, seed_id: str) -> list[GraphPath]:
        seed_node = self._node_id(SONG, seed_id)
        if seed_node not in self.graph:
            raise KeyError(f"Unknown song {seed_id!r}")

        found: list[GraphPath] = []
        seen: set[tuple[str, ...]] = set()

        def walk(
            current: str,
            nodes: tuple[str, ...],
            relations: tuple[str, ...],
            visited: frozenset[str],
        ) -> None:
            if len(found) >= self.settings.max_paths:
                return
            if len(relations) >= self.settings.max_graph_hops:
                return

            for neighbor in self.graph.neighbors(current):
                if neighbor in visited:
                    continue
                edge = self.graph.get_edge_data(current, neighbor)
                relation = edge["relation"]
                next_nodes = nodes + (neighbor,)
                next_relations = relations + (relation,)

                if self._node_type(neighbor) == SONG:
                    if neighbor == seed_node:
                        continue
                    if next_nodes in seen:
                        continue
                    seen.add(next_nodes)
                    node_types = tuple(self._node_type(node) for node in next_nodes)
                    labels = tuple(self._label(node) for node in next_nodes)
                    found.append(
                        GraphPath(
                            nodes=next_nodes,
                            node_types=node_types,
                            labels=labels,
                            relations=next_relations,
                            strength=self._path_strength(node_types),
                        )
                    )
                    continue

                walk(
                    neighbor,
                    next_nodes,
                    next_relations,
                    visited | {neighbor},
                )

        walk(seed_node, (seed_node,), (), frozenset({seed_node}))
        return found

    def candidates(self, seed_id: str) -> list[Candidate]:
        if seed_id in self._candidate_cache:
            return self._candidate_cache[seed_id]

        paths = self._collect_paths(seed_id)
        grouped: dict[str, list[GraphPath]] = {}
        for path in paths:
            candidate_id = self.graph.nodes[path.nodes[-1]]["entity_id"]
            grouped.setdefault(candidate_id, []).append(path)

        candidates: list[Candidate] = []
        for candidate_id, candidate_paths in grouped.items():
            candidate_paths.sort(key=lambda item: item.strength, reverse=True)
            best_strength = candidate_paths[0].strength
            graph_score = min(
                1.0,
                best_strength / self.settings.max_relation_strength,
            )
            candidates.append(
                Candidate(
                    song_id=candidate_id,
                    graph_score=graph_score,
                    paths=candidate_paths,
                )
            )

        candidates.sort(key=lambda item: (-item.graph_score, item.song_id))
        candidates = candidates[: self.settings.max_candidates]
        self._candidate_cache[seed_id] = candidates
        return candidates

    def candidate_map(self, seed_id: str) -> dict[str, Candidate]:
        return {candidate.song_id: candidate for candidate in self.candidates(seed_id)}

    @property
    def stats(self) -> dict[str, int]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }
