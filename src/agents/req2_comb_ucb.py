"""Requirement 2 agents: multiple campaigns with conflict graph and budget constraint."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..clairvoyants import CompactConflictGraphLP
from ..conflict_graph import ConflictGraph


def _build_init_schedule(conflict_graph: ConflictGraph, K: int) -> list[np.ndarray]:
    """Cover every (campaign i, nonzero bid k) in minimal conflict-free rounds."""
    N = conflict_graph.n_campaigns
    maximal_sets = conflict_graph.maximal_independent_sets()
    uncovered = set(range(N))
    cover_groups: list[list[int]] = []

    while uncovered:
        best_set = max(maximal_sets, key=lambda m: len(uncovered.intersection(m)))
        assigned = sorted(uncovered.intersection(best_set))
        cover_groups.append(assigned)
        uncovered.difference_update(assigned)

    schedule: list[np.ndarray] = []
    for group in cover_groups:
        for k in range(1, K):
            vec = np.zeros(N, dtype=int)
            vec[group] = k
            schedule.append(vec)
    return schedule


class _BaseCombCampaignAgent:
    """Shared semi-bandit estimation and budget/conflict bookkeeping."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        conf_scale: float = 0.5,
        seed: int | None = None,
    ) -> None:
        self.valuations = np.asarray(valuations, dtype=float)
        self.bids = np.asarray(bids, dtype=float)
        self.conflict_graph = conflict_graph
        self.N = len(self.valuations)
        self.K = len(self.bids)
        self.T = int(T)
        self.initial_budget = float(budget)
        self.remaining_budget = float(budget)
        self.rho = self.initial_budget / self.T
        self.conf_scale = float(conf_scale)
        self.rng = np.random.default_rng(seed)

        self.alpha_g = self.conflict_graph.independence_number()
        self.max_round_cost = float(self.alpha_g * np.max(self.bids))

        self.N_pulls = np.zeros((self.N, self.K), dtype=int)
        self.win_sum = np.zeros((self.N, self.K), dtype=float)
        self._init_schedule = _build_init_schedule(self.conflict_graph, self.K)
        self._init_idx = 0
        self.t = 0
        self.depleted = False

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        f_ucb = np.zeros((self.N, self.K), dtype=float)
        c_lcb = np.zeros((self.N, self.K), dtype=float)

        counts = np.maximum(self.N_pulls[:, 1:], 1)
        p_hat = self.win_sum[:, 1:] / counts
        rad = np.sqrt(self.conf_scale * np.log(max(self.t, 2)) / counts)
        p_ucb = np.minimum(1.0, p_hat + rad)
        p_lcb = np.maximum(0.0, p_hat - rad)
        # Win probability P(b >= m) is non-decreasing in bid b
        p_lcb = np.maximum.accumulate(p_lcb, axis=1)
        p_ucb = np.minimum.accumulate(p_ucb[:, ::-1], axis=1)[:, ::-1]

        margins = self.valuations[:, None] - self.bids[None, 1:]
        f_ucb[:, 1:] = np.where(margins >= 0.0, margins * p_ucb, margins * p_lcb)
        c_lcb[:, 1:] = self.bids[None, 1:] * p_lcb
        return f_ucb, c_lcb

    def update(self, bid_indices: np.ndarray, step_result: dict) -> None:
        won = step_result["won"]
        for i in range(self.N):
            k = int(bid_indices[i])
            if k > 0:
                self.N_pulls[i, k] += 1
                self.win_sum[i, k] += float(won[i])
        self.remaining_budget -= float(step_result["total_cost"])
        self.t += 1


class CombUCBNoBudgetAgent(_BaseCombCampaignAgent):
    """Combinatorial-UCB ignoring the budget constraint (greedy over maximal indep sets)."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        conf_scale: float = 0.5,
        seed: int | None = None,
    ) -> None:
        super().__init__(valuations, bids, conflict_graph, T, budget, conf_scale, seed)
        self.maximal_sets = self.conflict_graph.maximal_independent_sets()

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            return np.zeros(self.N, dtype=int)

        if self._init_idx < len(self._init_schedule):
            action = self._init_schedule[self._init_idx].copy()
            self._init_idx += 1
            return action

        f_ucb, _ = self._compute_bounds()
        best_bids = np.argmax(f_ucb, axis=1)
        best_vals = f_ucb[np.arange(self.N), best_bids]

        best_m = max(self.maximal_sets, key=lambda m: float(np.sum(best_vals[list(m)])))
        action = np.zeros(self.N, dtype=int)
        action[list(best_m)] = best_bids[list(best_m)]
        return action


class BudgetedCombinatorialUCBAgent(_BaseCombCampaignAgent):
    """Combinatorial-UCB with budget constraint via CompactConflictGraphLP."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        conf_scale: float = 0.5,
        lp_update_every: int = 20,
        adaptive_rho: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__(valuations, bids, conflict_graph, T, budget, conf_scale, seed)
        self.lp_solver = CompactConflictGraphLP(self.conflict_graph, self.K)
        self.lp_update_every = max(1, int(lp_update_every))
        self.adaptive_rho = bool(adaptive_rho)
        self._cached_y: np.ndarray | None = None
        self._cached_z: list[np.ndarray] | None = None

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            return np.zeros(self.N, dtype=int)

        if self._init_idx < len(self._init_schedule):
            action = self._init_schedule[self._init_idx].copy()
            self._init_idx += 1
            return action

        if (
            self._cached_y is None
            or self.t < 100
            or (self.t % self.lp_update_every == 0)
        ):
            f_ucb, c_lcb = self._compute_bounds()
            target_rho = (
                float(np.clip(self.remaining_budget / max(self.T - self.t, 1), 0.0, self.max_round_cost))
                if self.adaptive_rho
                else self.rho
            )
            self._cached_y, self._cached_z, _, _ = self.lp_solver.solve(
                f_ucb, c_lcb, target_rho
            )
        return self.lp_solver.sample_action(self._cached_y, self._cached_z, self.rng)
