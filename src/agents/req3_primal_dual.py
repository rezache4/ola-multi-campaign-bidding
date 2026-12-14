"""Requirement 3 agent: Best-of-Both-Worlds Primal-Dual with conflict graph."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..conflict_graph import ConflictGraph


class _StableHedge:
    """Numerically stable Hedge (multiplicative weights) over K discrete actions."""

    def __init__(self, n_arms: int, eta: float) -> None:
        self.n_arms = int(n_arms)
        self.eta = float(eta)
        self.log_weights = np.zeros(self.n_arms, dtype=float)

    def probs(self) -> np.ndarray:
        shifted = self.log_weights - np.max(self.log_weights)
        w = np.exp(shifted)
        return w / np.sum(w)

    def update(self, losses: np.ndarray) -> None:
        self.log_weights -= self.eta * np.asarray(losses, dtype=float)
        self.log_weights -= np.max(self.log_weights)


class PrimalDualCombinatorialAgent:
    """Best-of-Both-Worlds Primal-Dual bidding agent for multiple campaigns + conflict graph.

    Uses full feedback (competing bids m_t) to run:
      - Primal: Hierarchical Hedge (outer Hedge over maximal independent sets M in I_max(G),
        inner Hedge per campaign i over bids B), minimizing regret on the Lagrangian payoff.
      - Dual: Online Gradient Descent (OGD) on multiplier lambda in [0, F_max / rho].
    """

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        dual_eta: float | None = None,
        primal_eta_scale: float = 4.0,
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
        self.rng = np.random.default_rng(seed)

        self.maximal_sets = self.conflict_graph.maximal_independent_sets()
        self.num_m = len(self.maximal_sets)
        self.alpha_g = self.conflict_graph.independence_number()
        self.max_bid = float(np.max(self.bids))
        self.max_val = float(np.max(self.valuations))
        self.max_round_cost = float(self.alpha_g * self.max_bid)

        F_max = self.alpha_g * self.max_val
        pos_bids = self.bids[1:]
        ratios = np.maximum(self.valuations[:, None] - pos_bids[None, :], 0.0) / pos_bids[None, :]
        self.lambda_max = float(min(F_max / max(self.rho, 1e-9), np.max(ratios)))
        self.dual_eta = (
            float(dual_eta)
            if dual_eta is not None
            else float(self.lambda_max / (max(self.max_round_cost, 1e-9) * np.sqrt(self.T)))
        )

        # Payoff range per campaign: [-(1 + lambda_max)*b_max, v_max]
        self._camp_range = self.max_val + (1.0 + self.lambda_max) * self.max_bid

        eta_inner = float(primal_eta_scale) * np.sqrt(8.0 * np.log(self.K) / self.T)
        eta_outer = float(primal_eta_scale) * np.sqrt(
            8.0 * np.log(max(self.num_m, 2)) / self.T
        )
        self.inner_hedges = [_StableHedge(self.K, eta_inner) for _ in range(self.N)]
        self.outer_hedge = _StableHedge(self.num_m, eta_outer)

        self.lmbd = 0.0
        self.t = 0
        self.depleted = False
        self._last_y: np.ndarray | None = None
        self._last_q: np.ndarray | None = None
        self._was_active_last_round = False
        self.lambda_history: list[float] = []

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            self._was_active_last_round = False
            return np.zeros(self.N, dtype=int)

        self._was_active_last_round = True
        y_t = self.outer_hedge.probs()
        q_t = np.stack([h.probs() for h in self.inner_hedges], axis=0)  # (N, K)
        self._last_y = y_t
        self._last_q = q_t

        m_idx = int(self.rng.choice(self.num_m, p=y_t))
        action = np.zeros(self.N, dtype=int)
        for camp in self.maximal_sets[m_idx]:
            action[camp] = int(self.rng.choice(self.K, p=q_t[camp]))
        return action

    def update(self, bid_indices: np.ndarray, step_result: dict) -> None:
        self.remaining_budget -= float(step_result["total_cost"])
        self.t += 1
        self.lambda_history.append(self.lmbd)

        if not self._was_active_last_round:
            return

        m_t = step_result["competing_bids"]
        if m_t is None:
            raise ValueError(
                "PrimalDualCombinatorialAgent requires full feedback (full_feedback=True)."
            )

        # Full-feedback win matrix (N, K): k=0 (abstain) always has 0 utility and 0 cost.
        won_full = self.bids[None, 1:] >= m_t[:, None]
        f_full = np.zeros((self.N, self.K), dtype=float)
        c_full = np.zeros((self.N, self.K), dtype=float)
        f_full[:, 1:] = (self.valuations[:, None] - self.bids[None, 1:]) * won_full
        c_full[:, 1:] = self.bids[None, 1:] * won_full

        # Per-campaign Lagrangian payoff r_t(i, k) = f_t(i, k) - lambda_t * c_t(i, k)
        r_t = f_full - self.lmbd * c_full
        y_t = self._last_y
        q_t = self._last_q

        # Expected payoff & cost under current primal distribution (y_t, q_t)
        camp_exp_r = np.sum(q_t * r_t, axis=1)
        camp_exp_c = np.sum(q_t * c_full, axis=1)

        outer_rewards = np.array(
            [float(np.sum(camp_exp_r[list(m_set)])) for m_set in self.maximal_sets],
            dtype=float,
        )
        exp_cost_t = float(
            sum(
                y_t[m_idx] * float(np.sum(camp_exp_c[list(m_set)]))
                for m_idx, m_set in enumerate(self.maximal_sets)
            )
        )

        # Rescale payoffs to losses in [0, 1] and update primal Hedges
        inner_losses = np.clip((self.max_val - r_t) / self._camp_range, 0.0, 1.0)
        for i, hedge in enumerate(self.inner_hedges):
            hedge.update(inner_losses[i])

        outer_losses = np.clip(
            (self.alpha_g * self.max_val - outer_rewards)
            / (self.alpha_g * self._camp_range),
            0.0,
            1.0,
        )
        self.outer_hedge.update(outer_losses)

        # Dual OGD update
        self.lmbd = float(
            np.clip(
                self.lmbd - self.dual_eta * (self.rho - exp_cost_t),
                0.0,
                self.lambda_max,
            )
        )
