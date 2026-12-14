"""Unit tests for Requirements 1 and 2 core modules and agents."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req1_single import BudgetedUCBAgent, UCB1NoBudgetAgent
from src.agents.req2_comb_ucb import BudgetedCombinatorialUCBAgent, CombUCBNoBudgetAgent
from src.clairvoyants import (
    CompactConflictGraphLP,
    solve_multi_campaign_bruteforce_lp,
    solve_single_campaign_lp,
)
from src.conflict_graph import ConflictGraph
from src.environments import MultiCampaignAuctionEnv, make_single_campaign_env


class TestConflictGraphAndLP(unittest.TestCase):
    def test_conflict_graph_triangle_and_pair(self) -> None:
        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        max_sets = cg.maximal_independent_sets()
        expected = [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4)]
        self.assertEqual(sorted(max_sets), expected)
        self.assertEqual(cg.independence_number(), 2)
        self.assertTrue(cg.is_independent_set([0, 3]))
        self.assertFalse(cg.is_independent_set([0, 1]))
        self.assertFalse(cg.is_independent_set([3, 4]))

    def test_compact_lp_matches_bruteforce(self) -> None:
        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
        env = MultiCampaignAuctionEnv(
            valuations=[0.90, 0.85, 0.80, 0.95, 0.75],
            bids=bids,
            conflict_graph=cg,
            T=100,
            budget=35.0,
            beta_params=[(2, 3), (3, 2), (2, 4), (4, 2), (2, 2)],
            seed=7,
        )
        f, c = env.true_expected_rewards_and_costs()
        compact_lp = CompactConflictGraphLP(cg, len(bids))

        for rho in [0.15, 0.35, 0.90]:
            y, z, compact_u, compact_c = compact_lp.solve(f, c, rho)
            bf_u, bf_c = solve_multi_campaign_bruteforce_lp(f, c, cg, rho)
            self.assertAlmostEqual(compact_u, bf_u, places=8)
            self.assertLessEqual(compact_c, rho + 1e-8)
            self.assertAlmostEqual(float(np.sum(y)), 1.0, places=8)
            # Sampled actions must always respect conflict graph
            rng = np.random.default_rng(123)
            for _ in range(30):
                action = compact_lp.sample_action(y, z, rng)
                active = np.flatnonzero(action > 0)
                self.assertTrue(cg.is_independent_set(active))

    def test_single_campaign_lp_respects_budget(self) -> None:
        bids = np.array([0.0, 0.2, 0.4, 0.6])
        env = make_single_campaign_env(0.85, bids, T=100, budget=15.0, beta_param=(2, 3), seed=0)
        f, c = env.true_expected_rewards_and_costs()
        gamma, opt_u, opt_c = solve_single_campaign_lp(f[0], c[0], rho=0.15)
        self.assertAlmostEqual(float(np.sum(gamma)), 1.0, places=8)
        self.assertLessEqual(opt_c, 0.15 + 1e-8)
        self.assertGreater(opt_u, 0.0)

    def test_analytical_single_lp_matches_scipy(self) -> None:
        from scipy import optimize

        rng = np.random.default_rng(99)
        for _ in range(25):
            K = 6
            f = rng.uniform(-0.2, 1.0, size=K)
            c = rng.uniform(0.0, 0.8, size=K)
            f[0] = 0.0
            c[0] = 0.0
            rho = float(rng.uniform(0.05, 0.70))

            gamma, opt_u, opt_c = solve_single_campaign_lp(f, c, rho)
            res = optimize.linprog(
                c=-f,
                A_ub=c[None, :],
                b_ub=np.array([rho]),
                A_eq=np.ones((1, K)),
                b_eq=np.array([1.0]),
                bounds=(0.0, 1.0),
                method="highs",
            )
            self.assertTrue(res.success)
            self.assertAlmostEqual(opt_u, float(-res.fun), places=10)
            self.assertAlmostEqual(float(np.sum(gamma)), 1.0, places=10)
            self.assertLessEqual(opt_c, rho + 1e-10)


class TestEnvironmentAndAgents(unittest.TestCase):
    def test_gaussian_copula_marginals_and_correlation(self) -> None:
        cg = ConflictGraph(3, [])
        bids = np.array([0.0, 0.25, 0.50, 0.75])
        beta_params = [(2.0, 3.0), (3.0, 2.0), (2.0, 4.0)]

        env_indep = MultiCampaignAuctionEnv(
            [0.8, 0.8, 0.8], bids, cg, T=8000, budget=4000.0, beta_params=beta_params, corr=0.0, seed=11
        )
        env_corr = MultiCampaignAuctionEnv(
            [0.8, 0.8, 0.8], bids, cg, T=8000, budget=4000.0, beta_params=beta_params, corr=0.6, seed=11
        )

        true_p = env_indep.true_win_probabilities()
        for env in (env_indep, env_corr):
            for k in range(1, len(bids)):
                emp_p = np.mean(env.competing_bids <= bids[k], axis=0)
                np.testing.assert_allclose(emp_p, true_p[:, k], atol=0.025)

        corr_mat = np.corrcoef(env_corr.competing_bids, rowvar=False)
        self.assertGreater(corr_mat[0, 1], 0.45)
        self.assertGreater(corr_mat[1, 2], 0.45)

    def test_agents_respect_conflicts_and_budget(self) -> None:
        T = 500
        bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])

        # Req 1 agents
        for agent_cls in (UCB1NoBudgetAgent, BudgetedUCBAgent):
            env = make_single_campaign_env(0.85, bids, T=T, budget=75.0, beta_param=(2, 3), seed=5)
            agent = agent_cls(0.85, bids, T=T, budget=75.0, seed=5)
            spent = 0.0
            for _ in range(T):
                act = agent.act()
                res = env.step(act)
                agent.update(act, res)
                spent += res["total_cost"]
            self.assertLessEqual(spent, 75.0 + 1e-9)

        # Req 2 agents
        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        vals = [0.90, 0.85, 0.80, 0.95, 0.75]
        bparams = [(2, 3), (3, 2), (2, 4), (4, 2), (2, 2)]
        for agent_cls in (CombUCBNoBudgetAgent, BudgetedCombinatorialUCBAgent):
            env = MultiCampaignAuctionEnv(vals, bids, cg, T=T, budget=150.0, beta_params=bparams, seed=9)
            agent = agent_cls(vals, bids, cg, T=T, budget=150.0, seed=9)
            spent = 0.0
            for _ in range(T):
                act = agent.act()
                self.assertTrue(cg.is_independent_set(np.flatnonzero(act > 0)))
                res = env.step(act)
                agent.update(act, res)
                spent += res["total_cost"]
            self.assertLessEqual(spent, 150.0 + 1e-9)

    def test_monotone_confidence_bounds(self) -> None:
        bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
        a1 = BudgetedUCBAgent(0.85, bids, T=1000, budget=150.0, seed=1)
        a1.N_pulls = np.array([0, 100, 1, 100, 1, 100])
        a1.win_sum = np.array([0.0, 40.0, 0.0, 70.0, 0.0, 90.0])
        a1.t = 302
        f1_ucb, c1_lcb = a1._compute_bounds()
        p1_lcb = c1_lcb[1:] / bids[1:]
        p1_ucb = f1_ucb[1:] / (0.85 - bids[1:])
        self.assertTrue(np.all(np.diff(p1_lcb) >= -1e-12))
        self.assertTrue(np.all(np.diff(p1_ucb) >= -1e-12))
        # Unseen high bid (k=2) inherits positive LCB from k=1
        self.assertGreater(p1_lcb[1], 0.0)

        cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
        vals = [0.90, 0.85, 0.80, 0.95, 0.80]
        a2 = BudgetedCombinatorialUCBAgent(vals, bids, cg, T=1000, budget=220.0, adaptive_rho=True, seed=2)
        a2.N_pulls[:, 1:] = np.array([[50, 1, 50, 1, 50]] * 5)
        a2.win_sum[:, 1:] = np.array([[20.0, 0.0, 35.0, 0.0, 45.0]] * 5)
        a2.t = 250
        f2_ucb, c2_lcb = a2._compute_bounds()
        p2_lcb = c2_lcb[:, 1:] / bids[None, 1:]
        p2_ucb = f2_ucb[:, 1:] / (np.array(vals)[:, None] - bids[None, 1:])
        self.assertTrue(np.all(np.diff(p2_lcb, axis=1) >= -1e-12))
        self.assertTrue(np.all(np.diff(p2_ucb, axis=1) >= -1e-12))


if __name__ == "__main__":
    unittest.main()
