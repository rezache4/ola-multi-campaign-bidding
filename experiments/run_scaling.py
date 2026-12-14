"""Empirical horizon-scaling benchmark across T in {5k, 10k, 20k, 40k}."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req1_single import BudgetedUCBAgent
from src.agents.req2_comb_ucb import BudgetedCombinatorialUCBAgent
from src.agents.req3_primal_dual import PrimalDualCombinatorialAgent
from src.clairvoyants import CompactConflictGraphLP, solve_single_campaign_lp
from src.conflict_graph import ConflictGraph
from src.environments import MultiCampaignAuctionEnv, make_single_campaign_env
from src.runner import plot_scaling_panel, run_trials


def _ols_loglog_slope(T_values: list[int], reg_means: list[float]) -> float:
    x = np.log(np.asarray(T_values, dtype=float))
    y = np.log(np.maximum(np.asarray(reg_means, dtype=float), 1e-6))
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def main() -> None:
    t0 = time.perf_counter()
    T_values = [5_000, 10_000, 20_000, 40_000]
    n_trials = 8

    bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    # Req 1 setup
    v1 = 0.85
    beta1 = (2.0, 3.0)
    rho1 = 0.15
    ref1 = make_single_campaign_env(v1, bids, T=100, budget=100 * rho1, beta_param=beta1, seed=0)
    f1, c1 = ref1.true_expected_rewards_and_costs()
    _, opt1, _ = solve_single_campaign_lp(f1[0], c1[0], rho1)

    # Req 2 / 3 setup
    vals = np.array([0.90, 0.85, 0.80, 0.95, 0.75])
    beta_params = [(2.0, 3.0), (3.0, 2.0), (2.0, 4.0), (4.0, 2.0), (2.0, 2.0)]
    cg = ConflictGraph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
    lp = CompactConflictGraphLP(cg, len(bids))
    rho2 = 0.22
    ref2 = MultiCampaignAuctionEnv(vals, bids, cg, T=100, budget=100 * rho2, beta_params=beta_params, seed=0)
    f2, c2 = ref2.true_expected_rewards_and_costs()
    _, _, opt2, _ = lp.solve(f2, c2, rho2)

    series_specs = [
        ("Req 1: Budgeted UCB ($\\rho=0.15$)", "req1"),
        ("Req 2: Budgeted Comb-UCB ($\\rho=0.22$)", "req2"),
        ("Req 3: Primal-Dual ($\\rho=0.22$)", "req3"),
    ]
    scaling_results: dict[str, dict] = {}

    for label, key in series_specs:
        reg_means, reg_ses, dep_fracs = [], [], []
        for T in T_values:
            if key == "req1":
                B = rho1 * T
                res = run_trials(
                    env_factory=lambda s, T=T, B=B: make_single_campaign_env(v1, bids, T=T, budget=B, beta_param=beta1, seed=s),
                    agent_factory=lambda s, T=T, B=B: BudgetedUCBAgent(v1, bids, T=T, budget=B, seed=s),
                    opt_per_round=opt1,
                    true_expected_f=f1,
                    n_trials=n_trials,
                    base_seed=800 + T,
                )
            elif key == "req2":
                B = rho2 * T
                res = run_trials(
                    env_factory=lambda s, T=T, B=B: MultiCampaignAuctionEnv(vals, bids, cg, T=T, budget=B, beta_params=beta_params, seed=s),
                    agent_factory=lambda s, T=T, B=B: BudgetedCombinatorialUCBAgent(vals, bids, cg, T=T, budget=B, lp_update_every=25, seed=s),
                    opt_per_round=opt2,
                    true_expected_f=f2,
                    n_trials=n_trials,
                    base_seed=800 + T,
                )
            else:
                B = rho2 * T
                res = run_trials(
                    env_factory=lambda s, T=T, B=B: MultiCampaignAuctionEnv(vals, bids, cg, T=T, budget=B, beta_params=beta_params, seed=s),
                    agent_factory=lambda s, T=T, B=B: PrimalDualCombinatorialAgent(vals, bids, cg, T=T, budget=B, seed=s),
                    opt_per_round=opt2,
                    true_expected_f=f2,
                    n_trials=n_trials,
                    base_seed=800 + T,
                    full_feedback=True,
                )

            reg_means.append(res["final_pseudo_regret_mean"])
            reg_ses.append(res["final_pseudo_regret_se"])
            dep_fracs.append(res["depletion_round_mean"] / T)

        scaling_results[label] = {
            "T_values": T_values,
            "regret_mean": reg_means,
            "regret_se": reg_ses,
            "depletion_frac_mean": dep_fracs,
            "loglog_slope": _ols_loglog_slope(T_values, reg_means),
        }

    fig_path = PROJECT_ROOT / "results" / "figures" / "scaling_sublinear_regret.png"
    plot_scaling_panel(scaling_results, fig_path)

    out = {
        "n_trials": n_trials,
        "T_values": T_values,
        "series": scaling_results,
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_json = PROJECT_ROOT / "results" / "scaling_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
