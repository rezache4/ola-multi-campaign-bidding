"""Auction simulation environments for Requirements 1-4."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats

from .conflict_graph import ConflictGraph


class SequenceAuctionEnv:
    """Repeated first-price auction environment driven by an explicit sequence m_t."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        budget: float,
        competing_bids: np.ndarray,
    ) -> None:
        self.valuations = np.asarray(valuations, dtype=float)
        self.bids = np.asarray(bids, dtype=float)
        self.conflict_graph = conflict_graph
        self.budget = float(budget)
        self.competing_bids = np.asarray(competing_bids, dtype=float)

        if self.competing_bids.ndim != 2:
            raise ValueError("competing_bids must be a 2D array of shape (T, N).")

        self.T, self.N = self.competing_bids.shape
        self.K = len(self.bids)
        self.rho = self.budget / self.T

        if len(self.valuations) != self.N or self.N != self.conflict_graph.n_campaigns:
            raise ValueError("Mismatch between valuations, competing_bids, and conflict_graph.")
        if self.K < 2 or not np.isclose(self.bids[0], 0.0):
            raise ValueError("bids must have length >= 2 with bids[0] == 0.0 (abstain).")

        self.t = 0

    def empirical_rewards_and_costs(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute empirical average (f_hat, c_hat) over all T rounds for adversarial OPT^A."""
        # win_mask: shape (T, N, K)
        win_mask = self.bids[None, None, 1:] >= self.competing_bids[:, :, None]
        emp_win_prob = np.mean(win_mask, axis=0)

        f_hat = np.zeros((self.N, self.K), dtype=float)
        c_hat = np.zeros((self.N, self.K), dtype=float)
        f_hat[:, 1:] = (self.valuations[:, None] - self.bids[None, 1:]) * emp_win_prob
        c_hat[:, 1:] = self.bids[None, 1:] * emp_win_prob
        return f_hat, c_hat

    def step(self, bid_indices: Sequence[int] | np.ndarray, full_feedback: bool = False) -> dict:
        """Advance the environment by one round given bid index per campaign."""
        if self.t >= self.T:
            raise RuntimeError("Environment horizon T has already been reached.")

        idx = np.asarray(bid_indices, dtype=int)
        if idx.shape != (self.N,):
            raise ValueError(f"Expected bid_indices shape {(self.N,)}, got {idx.shape}.")
        if np.any((idx < 0) | (idx >= self.K)):
            raise ValueError("Bid index out of range.")

        active = np.flatnonzero(idx > 0)
        if not self.conflict_graph.is_independent_set(active):
            raise ValueError(
                f"Active campaigns {active.tolist()} violate conflict graph edges."
            )

        m_t = self.competing_bids[self.t]
        chosen_bids = self.bids[idx]
        won = (idx > 0) & (chosen_bids >= m_t)

        utilities = np.where(won, self.valuations - chosen_bids, 0.0)
        costs = np.where(won, chosen_bids, 0.0)

        self.t += 1
        return {
            "won": won,
            "utilities": utilities,
            "costs": costs,
            "total_utility": float(np.sum(utilities)),
            "total_cost": float(np.sum(costs)),
            "competing_bids": m_t.copy() if full_feedback else None,
        }


class MultiCampaignAuctionEnv(SequenceAuctionEnv):
    """Stochastic first-price auction environment across N campaigns with optional correlation."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        T: int,
        budget: float,
        beta_params: Sequence[tuple[float, float]],
        corr: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.beta_params = [(float(a), float(b)) for a, b in beta_params]
        self.corr = float(corr)
        self.seed = seed
        N = len(valuations)

        if len(self.beta_params) != N:
            raise ValueError("beta_params length must match number of campaigns.")
        if N > 1 and not (-1.0 / (N - 1) <= self.corr <= 1.0):
            raise ValueError("corr must produce a positive semi-definite equicorrelation matrix.")

        rng = np.random.default_rng(seed)
        m_bids = self._sample_competing_bids(rng, int(T), N)
        super().__init__(valuations, bids, conflict_graph, budget, m_bids)

    def _sample_competing_bids(self, rng: np.random.Generator, T: int, N: int) -> np.ndarray:
        m_bids = np.zeros((T, N), dtype=float)
        if np.isclose(self.corr, 0.0) or N == 1:
            for i, (a_i, b_i) in enumerate(self.beta_params):
                m_bids[:, i] = rng.beta(a_i, b_i, size=T)
            return m_bids

        cov = (1.0 - self.corr) * np.eye(N) + self.corr * np.ones((N, N))
        z = rng.multivariate_normal(np.zeros(N), cov, size=T)
        u = np.clip(stats.norm.cdf(z), 1e-12, 1.0 - 1e-12)
        for i, (a_i, b_i) in enumerate(self.beta_params):
            m_bids[:, i] = stats.beta.ppf(u[:, i], a_i, b_i)
        return m_bids

    def true_win_probabilities(self) -> np.ndarray:
        """Return exact analytical win probabilities P(b_k >= m_i) of shape (N, K)."""
        probs = np.zeros((self.N, self.K), dtype=float)
        for i, (a_i, b_i) in enumerate(self.beta_params):
            probs[i, 0] = 0.0
            probs[i, 1:] = stats.beta.cdf(self.bids[1:], a_i, b_i)
        return probs

    def true_expected_rewards_and_costs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return analytical expected (f, c) matrices of shape (N, K)."""
        probs = self.true_win_probabilities()
        f = (self.valuations[:, None] - self.bids[None, :]) * probs
        c = self.bids[None, :] * probs
        f[:, 0] = 0.0
        c[:, 0] = 0.0
        return f, c


class PiecewiseStationaryAuctionEnv(SequenceAuctionEnv):
    """Slightly non-stationary (piecewise-stationary) stochastic auction environment."""

    def __init__(
        self,
        valuations: Sequence[float],
        bids: Sequence[float],
        conflict_graph: ConflictGraph,
        budget: float,
        phase_beta_params: Sequence[Sequence[tuple[float, float]]],
        phase_lengths: Sequence[int],
        seed: int | None = None,
    ) -> None:
        if len(phase_beta_params) != len(phase_lengths):
            raise ValueError("phase_beta_params and phase_lengths must have equal length.")

        self.phase_beta_params = [
            [(float(a), float(b)) for a, b in phase] for phase in phase_beta_params
        ]
        self.phase_lengths = [int(L) for L in phase_lengths]
        self.seed = seed

        rng = np.random.default_rng(seed)
        N = len(valuations)
        blocks: list[np.ndarray] = []
        for phase, length in zip(self.phase_beta_params, self.phase_lengths):
            if len(phase) != N:
                raise ValueError("Each phase must specify Beta parameters for all N campaigns.")
            block = np.zeros((length, N), dtype=float)
            for i, (a_i, b_i) in enumerate(phase):
                block[:, i] = rng.beta(a_i, b_i, size=length)
            blocks.append(block)

        competing_bids = np.vstack(blocks)
        super().__init__(valuations, bids, conflict_graph, budget, competing_bids)

    def phase_true_rewards_and_costs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return analytical (f_p, c_p) matrices for each stationary phase."""
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for phase in self.phase_beta_params:
            probs = np.zeros((self.N, self.K), dtype=float)
            for i, (a_i, b_i) in enumerate(phase):
                probs[i, 1:] = stats.beta.cdf(self.bids[1:], a_i, b_i)
            f_p = (self.valuations[:, None] - self.bids[None, :]) * probs
            c_p = self.bids[None, :] * probs
            f_p[:, 0] = 0.0
            c_p[:, 0] = 0.0
            out.append((f_p, c_p))
        return out

    def per_phase_clairvoyant_series(self, lp_solver, rho: float) -> tuple[np.ndarray, list[float]]:
        """Return per-round OPT_{p(t)}(rho) array of length T and list of phase OPT values."""
        phase_opts: list[float] = []
        series_blocks: list[np.ndarray] = []
        for (f_p, c_p), length in zip(self.phase_true_rewards_and_costs(), self.phase_lengths):
            _, _, opt_u, _ = lp_solver.solve(f_p, c_p, rho)
            phase_opts.append(opt_u)
            series_blocks.append(np.full(length, opt_u, dtype=float))
        return np.concatenate(series_blocks), phase_opts


def make_single_campaign_env(
    valuation: float,
    bids: Sequence[float],
    T: int,
    budget: float,
    beta_param: tuple[float, float],
    seed: int | None = None,
) -> MultiCampaignAuctionEnv:
    """Construct a single-campaign stochastic first-price auction environment."""
    return MultiCampaignAuctionEnv(
        valuations=[valuation],
        bids=bids,
        conflict_graph=ConflictGraph(1, []),
        T=T,
        budget=budget,
        beta_params=[beta_param],
        corr=0.0,
        seed=seed,
    )


def make_highly_nonstationary_env(
    valuations: Sequence[float],
    bids: Sequence[float],
    conflict_graph: ConflictGraph,
    T: int,
    budget: float,
    seed: int | None = None,
) -> SequenceAuctionEnv:
    """Construct a rapidly changing, non-stochastic competing-bid sequence for Req 3."""
    N = len(valuations)
    rng = np.random.default_rng(seed)
    t_grid = np.arange(T, dtype=float)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]

    # Rapidly oscillating mean + frequent step perturbations every 250 rounds
    smooth_wave = 0.42 + 0.30 * np.sin(2.0 * np.pi * t_grid / 250.0 + phases)
    block_idx = (np.arange(T) // 250)[:, None]
    step_shift = 0.14 * np.where((block_idx + np.arange(N)[None, :]) % 2 == 0, 1.0, -1.0)
    noise = rng.normal(0.0, 0.05, size=(T, N))

    m_bids = np.clip(smooth_wave + step_shift + noise, 0.02, 0.98)
    return SequenceAuctionEnv(valuations, bids, conflict_graph, budget, m_bids)


def make_adversarial_hard_env(
    valuations: Sequence[float],
    bids: Sequence[float],
    conflict_graph: ConflictGraph,
    T: int,
    budget: float,
    mode: str = "late_good",
    seed: int | None = None,
) -> SequenceAuctionEnv:
    """Construct a classic BwK adversarial hard instance (two halves with abrupt shift)."""
    N = len(valuations)
    rng = np.random.default_rng(seed)
    m_bids = np.zeros((T, N), dtype=float)
    half = T // 2

    # First half: campaigns 0 & 3 require bid >= 0.45; others are very competitive
    m_bids[:half, :] = 0.85
    m_bids[:half, 0] = 0.40 + rng.uniform(-0.02, 0.02, size=half)
    m_bids[:half, 3] = 0.40 + rng.uniform(-0.02, 0.02, size=half)

    # Second half
    if mode == "late_good":
        m_bids[half:, :] = 0.85
        m_bids[half:, 0] = 0.11 + rng.uniform(-0.02, 0.02, size=T - half)
        m_bids[half:, 3] = 0.11 + rng.uniform(-0.02, 0.02, size=T - half)
    elif mode == "late_bad":
        m_bids[half:, :] = 0.99
    else:
        raise ValueError(f"Unknown adversarial mode: {mode}")

    m_bids = np.clip(m_bids, 0.01, 0.99)
    return SequenceAuctionEnv(valuations, bids, conflict_graph, budget, m_bids)
