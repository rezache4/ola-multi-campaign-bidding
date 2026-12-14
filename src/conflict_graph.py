"""Conflict graph utilities for mutually exclusive advertising campaigns."""

from __future__ import annotations

from typing import Iterable

import networkx as nx


class ConflictGraph:
    """Undirected conflict graph over advertising campaigns.

    Nodes are campaign indices ``0 .. n_campaigns - 1``. An edge ``(u, v)``
    means campaigns ``u`` and ``v`` are mutually exclusive and cannot be
    simultaneously bid on in the same round.
    """

    def __init__(self, n_campaigns: int, edges: Iterable[tuple[int, int]]) -> None:
        if n_campaigns < 1:
            raise ValueError("n_campaigns must be at least 1.")
        self.n_campaigns = int(n_campaigns)

        dedup_edges: set[tuple[int, int]] = set()
        self._adj: list[set[int]] = [set() for _ in range(self.n_campaigns)]

        for u, v in edges:
            u_int, v_int = int(u), int(v)
            if not (0 <= u_int < self.n_campaigns and 0 <= v_int < self.n_campaigns):
                raise ValueError(
                    f"Edge ({u}, {v}) out of bounds for n_campaigns={self.n_campaigns}."
                )
            if u_int == v_int:
                raise ValueError(f"Self-loop ({u}, {v}) is not allowed.")
            edge = (min(u_int, v_int), max(u_int, v_int))
            dedup_edges.add(edge)
            self._adj[u_int].add(v_int)
            self._adj[v_int].add(u_int)

        self.edges: tuple[tuple[int, int], ...] = tuple(sorted(dedup_edges))
        self._nx_graph = nx.Graph()
        self._nx_graph.add_nodes_from(range(self.n_campaigns))
        self._nx_graph.add_edges_from(self.edges)

        self._maximal_indep_sets: list[tuple[int, ...]] | None = None

    def neighbors(self, campaign: int) -> frozenset[int]:
        """Return the set of campaigns conflicting with ``campaign``."""
        return frozenset(self._adj[campaign])

    def is_independent_set(self, active_campaigns: Iterable[int]) -> bool:
        """Return True iff no two campaigns in ``active_campaigns`` share an edge."""
        active = set(int(c) for c in active_campaigns)
        for c in active:
            if not (0 <= c < self.n_campaigns):
                return False
            if self._adj[c] & active:
                return False
        return True

    def maximal_independent_sets(self) -> list[tuple[int, ...]]:
        """Return all maximal independent sets sorted lexicographically."""
        if self._maximal_indep_sets is None:
            complement = nx.complement(self._nx_graph)
            cliques = [tuple(sorted(c)) for c in nx.find_cliques(complement)]
            cliques.sort(key=lambda s: (len(s), s))
            self._maximal_indep_sets = cliques
        return list(self._maximal_indep_sets)

    def all_independent_sets(self) -> list[tuple[int, ...]]:
        """Enumerate all independent sets (including empty set) for small-graph tests."""
        indep_sets: list[tuple[int, ...]] = []

        def backtrack(idx: int, current: list[int]) -> None:
            if idx == self.n_campaigns:
                indep_sets.append(tuple(current))
                return
            backtrack(idx + 1, current)
            if not (self._adj[idx] & set(current)):
                current.append(idx)
                backtrack(idx + 1, current)
                current.pop()

        backtrack(0, [])
        indep_sets.sort(key=lambda s: (len(s), s))
        return indep_sets

    def independence_number(self) -> int:
        """Return alpha(G), the size of the largest independent set."""
        return max(len(m) for m in self.maximal_independent_sets())

    def to_networkx(self) -> nx.Graph:
        """Return a copy of the underlying NetworkX graph."""
        return self._nx_graph.copy()

