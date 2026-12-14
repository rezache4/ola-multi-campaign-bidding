"""Requirement 1 agents: single-campaign stochastic first-price auction."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..clairvoyants import solve_single_campaign_lp


class _BaseSingleCampaignAgent:
    """Shared statistics and safety guard for single-campaign UCB agents."""

    def __init__(
        self,
        valuation: float,
        bids: Sequence[float],
        T: int,
        budget: float,
        conf_scale: float = 0.5,
        seed: int | None = None,
    ) -> None:
        self.valuation = float(valuation)
        self.bids = np.asarray(bids, dtype=float)
        self.K = len(self.bids)
        self.T = int(T)
        self.initial_budget = float(budget)
        self.remaining_budget = float(budget)
        self.rho = self.initial_budget / self.T
        self.conf_scale = float(conf_scale)
        self.rng = np.random.default_rng(seed)

        self.max_round_cost = float(np.max(self.bids))
        self.N_pulls = np.zeros(self.K, dtype=int)
        self.win_sum = np.zeros(self.K, dtype=float)
        self.t = 0
        self.depleted = False

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        f_ucb = np.zeros(self.K, dtype=float)
        c_lcb = np.zeros(self.K, dtype=float)

        counts = np.maximum(self.N_pulls[1:], 1)
        p_hat = self.win_sum[1:] / counts
        rad = np.sqrt(self.conf_scale * np.log(max(self.t, 2)) / counts)
        p_ucb = np.minimum(1.0, p_hat + rad)
        p_lcb = np.maximum(0.0, p_hat - rad)
        # Win probability P(b >= m) is non-decreasing in bid b
        p_lcb = np.maximum.accumulate(p_lcb)
        p_ucb = np.minimum.accumulate(p_ucb[::-1])[::-1]

        margins = self.valuation - self.bids[1:]
        f_ucb[1:] = np.where(margins >= 0.0, margins * p_ucb, margins * p_lcb)
        c_lcb[1:] = self.bids[1:] * p_lcb
        return f_ucb, c_lcb

    def update(self, bid_indices: np.ndarray, step_result: dict) -> None:
        k = int(bid_indices[0])
        if k > 0:
            self.N_pulls[k] += 1
            self.win_sum[k] += float(step_result["won"][0])
        self.remaining_budget -= float(step_result["total_cost"])
        self.t += 1


class UCB1NoBudgetAgent(_BaseSingleCampaignAgent):
    """Standard UCB1 ignoring the budget constraint (stops only when budget runs out)."""

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            return np.array([0], dtype=int)

        unpulled = np.flatnonzero(self.N_pulls[1:] == 0)
        if len(unpulled) > 0:
            return np.array([int(unpulled[0] + 1)], dtype=int)

        f_ucb, _ = self._compute_bounds()
        k_star = int(np.argmax(f_ucb))
        return np.array([k_star], dtype=int)


class BudgetedUCBAgent(_BaseSingleCampaignAgent):
    """UCB-like budgeted bidding strategy solving an optimistic LP per round."""

    def act(self) -> np.ndarray:
        if self.remaining_budget < self.max_round_cost:
            self.depleted = True
            return np.array([0], dtype=int)

        unpulled = np.flatnonzero(self.N_pulls[1:] == 0)
        if len(unpulled) > 0:
            return np.array([int(unpulled[0] + 1)], dtype=int)

        f_ucb, c_lcb = self._compute_bounds()
        gamma_t, _, _ = solve_single_campaign_lp(f_ucb, c_lcb, self.rho)
        k_t = int(self.rng.choice(self.K, p=gamma_t))
        return np.array([k_t], dtype=int)
