"""Unit tests for Requirements 3 and 4 agents and environments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req3_primal_dual import PrimalDualCombinatorialAgent
from src.agents.req4_nonstationary import CUSUMCombUCBAgent, SlidingWindowCombUCBAgent
from src.clairvoyants import CompactConflictGraphLP, solve_joint_piecewise_lp
from src.conflict_graph import ConflictGraph
from src.environments import (
    MultiCampaignAuctionEnv,
    PiecewiseStationaryAuctionEnv,
    make_adversarial_hard_env,
)


class TestReq3PrimalDual(unittest.TestCase):
    def test_primal_dual_respects_conflicts_and_budget(self) -> None:
        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        vals = [0.90, 0.85, 0.80, 0.95, 0.75]
        bids = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]
        T = 600
        budget = 132.0

        envs = [
            MultiCampaignAuctionEnv(
                vals, bids, cg, T=T, budget=budget,
                beta_params=[(2, 3), (3, 2), (2, 4), (4, 2), (2, 2)], seed=1,
            ),
            make_adversarial_hard_env(vals, bids, cg, T=T, budget=budget, mode="late_good", seed=2),
        ]
        for env in envs:
            agent = PrimalDualCombinatorialAgent(vals, bids, cg, T=T, budget=budget, seed=10)
            spent = 0.0
            for _ in range(T):
                act = agent.act()
                self.assertTrue(cg.is_independent_set(np.flatnonzero(act > 0)))
                res = env.step(act, full_feedback=True)
                agent.update(act, res)
                spent += res["total_cost"]
            self.assertLessEqual(spent, budget + 1e-9)

    def test_decomposed_hedge_finds_best_superarm_unconstrained(self) -> None:
        # Loose budget (rho=2.0) -> lambda stays 0, PrimalDual should match best superarm utility.
        cg = ConflictGraph(3, [(0, 1)])
        vals = [0.9, 0.8, 0.85]
        bids = [0.0, 0.25, 0.50]
        T = 2500
        budget = 2.0 * T
        env = MultiCampaignAuctionEnv(
            vals, bids, cg, T=T, budget=budget, beta_params=[(1.5, 6.0), (6.0, 1.5), (1.5, 6.0)], seed=4
        )
        f, _ = env.true_expected_rewards_and_costs()
        opt_unconstrained = float(max(np.max(f[0]), np.max(f[1])) + np.max(f[2]))

        agent = PrimalDualCombinatorialAgent(vals, bids, cg, T=T, budget=budget, seed=4)
        total_u = 0.0
        for _ in range(T):
            act = agent.act()
            res = env.step(act, full_feedback=True)
            agent.update(act, res)
            total_u += res["total_utility"]

        avg_u = total_u / T
        self.assertGreater(avg_u, 0.90 * opt_unconstrained)


class TestReq4NonStationary(unittest.TestCase):
    def test_sliding_window_exact_counts(self) -> None:
        cg = ConflictGraph(3, [(0, 1)])
        vals = [0.9, 0.85, 0.8]
        bids = [0.0, 0.2, 0.4]
        W = 15
        T = 80
        env = MultiCampaignAuctionEnv(
            vals, bids, cg, T=T, budget=100.0, beta_params=[(2, 3), (2, 3), (2, 3)], seed=3
        )
        agent = SlidingWindowCombUCBAgent(
            vals, bids, cg, T=T, budget=100.0, window_size=W, lp_update_every=1, seed=3
        )
        hist_bids = []
        hist_won = []
        for _ in range(T):
            act = agent.act()
            self.assertTrue(cg.is_independent_set(np.flatnonzero(act > 0)))
            res = env.step(act)
            agent.update(act, res)
            hist_bids.append(act.copy())
            hist_won.append(res["won"].copy())

        # Verify incremental ring buffer matches brute-force last-W slice
        recent_bids = np.array(hist_bids[-W:])
        recent_won = np.array(hist_won[-W:])
        for i in range(3):
            for k in range(1, 3):
                mask = recent_bids[:, i] == k
                self.assertEqual(agent.pull_counts[i, k], int(np.sum(mask)))
                self.assertAlmostEqual(agent.win_counts[i, k], float(np.sum(recent_won[mask, i])))

    def test_cusum_detects_abrupt_shift_and_respects_budget(self) -> None:
        cg = ConflictGraph(2, [(0, 1)])
        vals = [0.9, 0.9]
        bids = [0.0, 0.3]
        phase_params = [[(6.0, 1.5), (6.0, 1.5)], [(1.5, 6.0), (1.5, 6.0)]]
        phase_lengths = [300, 300]
        budget = 90.0
        env = PiecewiseStationaryAuctionEnv(vals, bids, cg, budget, phase_params, phase_lengths, seed=7)
        agent = CUSUMCombUCBAgent(
            vals, bids, cg, T=600, budget=budget, M=30, eps=0.10, h=5.0, alpha=0.10, lp_update_every=1, seed=7
        )
        spent = 0.0
        for _ in range(600):
            act = agent.act()
            self.assertTrue(cg.is_independent_set(np.flatnonzero(act > 0)))
            res = env.step(act)
            agent.update(act, res)
            spent += res["total_cost"]

        self.assertLessEqual(spent, budget + 1e-9)
        post_shift_resets = [t_r for (t_r, _i, _k) in agent.reset_events if t_r >= 300]
        self.assertGreater(len(post_shift_resets), 0)

    def test_tight_lambda_max_and_joint_dynamic_lp(self) -> None:
        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        vals = [0.90, 0.85, 0.80, 0.95, 0.75]
        bids = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]
        pd = PrimalDualCombinatorialAgent(vals, bids, cg, T=1000, budget=220.0, seed=1)
        expected_ratio_bound = (0.95 - 0.15) / 0.15
        self.assertAlmostEqual(pd.lambda_max, expected_ratio_bound, places=8)

        # Joint dynamic LP must strictly beat fixed-rho per-phase LP when phase ROIs differ
        phase_lengths = [500, 500]
        phase_params = [
            [(6.0, 1.5), (6.0, 1.5), (6.0, 1.5), (6.0, 1.5), (6.0, 1.5)],
            [(1.5, 6.0), (6.0, 1.5), (6.0, 1.5), (1.5, 6.0), (6.0, 1.5)],
        ]
        env = PiecewiseStationaryAuctionEnv(vals, bids, cg, 220.0, phase_params, phase_lengths, seed=0)
        lp = CompactConflictGraphLP(cg, len(bids))
        per_phase_series, _ = env.per_phase_clairvoyant_series(lp, rho=0.22)
        joint = solve_joint_piecewise_lp(env.phase_true_rewards_and_costs(), phase_lengths, cg, 220.0)
        self.assertGreater(joint["total_utility"], float(np.sum(per_phase_series)) + 1.0)
        total_cost = sum(L * c for L, c in zip(phase_lengths, joint["phase_costs"]))
        self.assertLessEqual(total_cost, 220.0 + 1e-7)


if __name__ == "__main__":
    unittest.main()
