"""Requirement 4 agents: Sliding-Window and CUSUM Change-Detection Combinatorial-UCB."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..clairvoyants import CompactConflictGraphLP
from ..conflict_graph import ConflictGraph
from .req2_comb_ucb import _build_init_schedule


class SlidingWindowCombUCBAgent:
    """Budgeted Combinatorial-UCB with a sliding window of size W over semi-bandit feedback."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        window_size: int = 600,
        conf_scale: float = 0.5,
        lp_update_every: int = 20,
        adaptive_rho: bool = False,
        seed: int | None = None,
    ) -> None:
        self.valuations = np.asarray(valuations, dtype=float)
        self.bids = np.asarray(bids, dtype=float)
        self.conflict_graph = conflict_graph
        self.N = len(self.valuations)
        self.K = len(self.bids)
        self.T = int(T)
        self.W = int(window_size)
        self.initial_budget = float(budget)
        self.remaining_budget = float(budget)
        self.rho = self.initial_budget / self.T
        self.conf_scale = float(conf_scale)
        self.lp_update_every = max(1, int(lp_update_every))
        self.adaptive_rho = bool(adaptive_rho)
        self.rng = np.random.default_rng(seed)

        self.alpha_g = self.conflict_graph.independence_number()
        self.max_round_cost = float(self.alpha_g * np.max(self.bids))
        self.lp_solver = CompactConflictGraphLP(self.conflict_graph, self.K)

        # Circular buffer for O(N) incremental window updates
        self._buf_bids = np.zeros((self.W, self.N), dtype=int)
        self._buf_won = np.zeros((self.W, self.N), dtype=float)
        self._buf_ptr = 0
        self._buf_filled = 0

        self.pull_counts = np.zeros((self.N, self.K), dtype=int)
        self.win_counts = np.zeros((self.N, self.K), dtype=float)

        self._init_schedule = _build_init_schedule(self.conflict_graph, self.K)
        self._init_idx = 0
        self._cached_y: np.ndarray | None = None
        self._cached_z: list[np.ndarray] | None = None
        self.t = 0
        self.depleted = False

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        f_ucb = np.zeros((self.N, self.K), dtype=float)
        c_lcb = np.zeros((self.N, self.K), dtype=float)

        counts = self.pull_counts[:, 1:]
        wins = self.win_counts[:, 1:]
        eff_t = max(min(self.t, self.W), 2)

        p_ucb = np.ones((self.N, self.K - 1), dtype=float)
        p_lcb = np.zeros((self.N, self.K - 1), dtype=float)

        seen = counts > 0
        if np.any(seen):
            p_hat = np.zeros_like(p_ucb)
            p_hat[seen] = wins[seen] / counts[seen]
            rad = np.zeros_like(p_ucb)
            rad[seen] = np.sqrt(self.conf_scale * np.log(eff_t) / counts[seen])
            p_ucb[seen] = np.minimum(1.0, p_hat[seen] + rad[seen])
            p_lcb[seen] = np.maximum(0.0, p_hat[seen] - rad[seen])

        # Enforce monotonicity of win probabilities across increasing bids
        p_lcb = np.maximum.accumulate(p_lcb, axis=1)
        p_ucb = np.minimum.accumulate(p_ucb[:, ::-1], axis=1)[:, ::-1]

        margins = self.valuations[:, None] - self.bids[None, 1:]
        f_ucb[:, 1:] = np.where(margins >= 0.0, margins * p_ucb, margins * p_lcb)
        c_lcb[:, 1:] = self.bids[None, 1:] * p_lcb
        return f_ucb, c_lcb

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

    def update(self, bid_indices: np.ndarray, step_result: dict) -> None:
        won = step_result["won"]

        if self._buf_filled == self.W:
            for i in range(self.N):
                old_k = int(self._buf_bids[self._buf_ptr, i])
                if old_k > 0:
                    self.pull_counts[i, old_k] -= 1
                    self.win_counts[i, old_k] -= self._buf_won[self._buf_ptr, i]
        else:
            self._buf_filled += 1

        self._buf_bids[self._buf_ptr] = bid_indices
        self._buf_won[self._buf_ptr] = won.astype(float)
        for i in range(self.N):
            new_k = int(bid_indices[i])
            if new_k > 0:
                self.pull_counts[i, new_k] += 1
                self.win_counts[i, new_k] += float(won[i])

        self._buf_ptr = (self._buf_ptr + 1) % self.W
        self.remaining_budget -= float(step_result["total_cost"])
        self.t += 1


class CUSUMCombUCBAgent:
    """Budgeted Combinatorial-UCB with per-base-arm O(1) CUSUM change detection."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        M: int = 50,
        eps: float = 0.12,
        h: float = 8.0,
        alpha: float = 0.05,
        conf_scale: float = 0.5,
        lp_update_every: int = 20,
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
        self.M = int(M)
        self.eps = float(eps)
        self.h = float(h)
        self.alpha = float(alpha)
        self.conf_scale = float(conf_scale)
        self.lp_update_every = max(1, int(lp_update_every))
        self.rng = np.random.default_rng(seed)

        self.alpha_g = self.conflict_graph.independence_number()
        self.max_round_cost = float(self.alpha_g * np.max(self.bids))
        self.maximal_sets = self.conflict_graph.maximal_independent_sets()
        self.lp_solver = CompactConflictGraphLP(self.conflict_graph, self.K)

        self.N_pulls = np.zeros((self.N, self.K), dtype=int)
        self.win_sum = np.zeros((self.N, self.K), dtype=float)

        # Per-arm CUSUM state
        self.mu_ref = np.zeros((self.N, self.K), dtype=float)
        self.g_pos = np.zeros((self.N, self.K), dtype=float)
        self.g_neg = np.zeros((self.N, self.K), dtype=float)
        self.n_resets = np.zeros((self.N, self.K), dtype=int)
        self.reset_events: list[tuple[int, int, int]] = []

        self._init_schedule = _build_init_schedule(self.conflict_graph, self.K)
        self._init_idx = 0
        self._cached_y: np.ndarray | None = None
        self._cached_z: list[np.ndarray] | None = None
        self._force_lp_resolve = True
        self.t = 0
        self.depleted = False

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        f_ucb = np.zeros((self.N, self.K), dtype=float)
        c_lcb = np.zeros((self.N, self.K), dtype=float)

        counts = self.N_pulls[:, 1:]
        wins = self.win_sum[:, 1:]
        total_post_reset = max(int(np.sum(counts)), 2)

        p_ucb = np.ones((self.N, self.K - 1), dtype=float)
        p_lcb = np.zeros((self.N, self.K - 1), dtype=float)

        seen = counts > 0
        if np.any(seen):
            p_hat = np.zeros_like(p_ucb)
            p_hat[seen] = wins[seen] / counts[seen]
            rad = np.zeros_like(p_ucb)
            rad[seen] = np.sqrt(self.conf_scale * np.log(total_post_reset) / counts[seen])
            p_ucb[seen] = np.minimum(1.0, p_hat[seen] + rad[seen])
            p_lcb[seen] = np.maximum(0.0, p_hat[seen] - rad[seen])

        # Enforce monotonicity of win probabilities across increasing bids
        p_lcb = np.maximum.accumulate(p_lcb, axis=1)
        p_ucb = np.minimum.accumulate(p_ucb[:, ::-1], axis=1)[:, ::-1]

        margins = self.valuations[:, None] - self.bids[None, 1:]
        f_ucb[:, 1:] = np.where(margins >= 0.0, margins * p_ucb, margins * p_lcb)
        c_lcb[:, 1:] = self.bids[None, 1:] * p_lcb
        return f_ucb, c_lcb

    def _random_conflict_free_action(self) -> np.ndarray:
        m_set = self.maximal_sets[int(self.rng.integers(len(self.maximal_sets)))]
        action = np.zeros(self.N, dtype=int)
        for camp in m_set:
            action[camp] = int(self.rng.integers(1, self.K))
        return action

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            return np.zeros(self.N, dtype=int)

        if self._init_idx < len(self._init_schedule):
            action = self._init_schedule[self._init_idx].copy()
            self._init_idx += 1
            return action

        if self.rng.random() < self.alpha:
            return self._random_conflict_free_action()

        if (
            self._force_lp_resolve
            or self._cached_y is None
            or self.t < 100
            or (self.t % self.lp_update_every == 0)
        ):
            f_ucb, c_lcb = self._compute_bounds()
            self._cached_y, self._cached_z, _, _ = self.lp_solver.solve(
                f_ucb, c_lcb, self.rho
            )
            self._force_lp_resolve = False

        return self.lp_solver.sample_action(self._cached_y, self._cached_z, self.rng)

    def update(self, bid_indices: np.ndarray, step_result: dict) -> None:
        won = step_result["won"]
        for i in range(self.N):
            k = int(bid_indices[i])
            if k <= 0:
                continue
            w = float(won[i])
            self.N_pulls[i, k] += 1
            self.win_sum[i, k] += w
            n_ik = self.N_pulls[i, k]

            if n_ik < self.M:
                continue
            if n_ik == self.M:
                self.mu_ref[i, k] = self.win_sum[i, k] / self.M
                self.g_pos[i, k] = 0.0
                self.g_neg[i, k] = 0.0
                continue

            # Detection phase
            s_pos = w - self.mu_ref[i, k] - self.eps
            s_neg = self.mu_ref[i, k] - w - self.eps
            self.g_pos[i, k] = max(0.0, self.g_pos[i, k] + s_pos)
            self.g_neg[i, k] = max(0.0, self.g_neg[i, k] + s_neg)

            if self.g_pos[i, k] > self.h or self.g_neg[i, k] > self.h:
                self.N_pulls[i, k] = 0
                self.win_sum[i, k] = 0.0
                self.mu_ref[i, k] = 0.0
                self.g_pos[i, k] = 0.0
                self.g_neg[i, k] = 0.0
                self.n_resets[i, k] += 1
                self.reset_events.append((self.t, i, k))
                self._force_lp_resolve = True

        self.remaining_budget -= float(step_result["total_cost"])
        self.t += 1
