"""Run Requirement 1 experiments: Single campaign, stochastic environment."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req1_single import BudgetedUCBAgent, UCB1NoBudgetAgent
from src.clairvoyants import solve_single_campaign_lp
from src.environments import make_single_campaign_env
from src.runner import plot_regret_and_budget, run_trials


def run_regime(
    name: str,
    rho: float,
    T: int,
    n_trials: int,
    valuation: float,
    bids: np.ndarray,
    beta_param: tuple[float, float],
    fig_path: Path,
) -> dict:
    budget = rho * T
    ref_env = make_single_campaign_env(valuation, bids, T=T, budget=budget, beta_param=beta_param, seed=0)
    true_f, true_c = ref_env.true_expected_rewards_and_costs()
    opt_gamma, opt_u, opt_c = solve_single_campaign_lp(true_f[0], true_c[0], rho)

    ucb1_res = run_trials(
        env_factory=lambda s: make_single_campaign_env(valuation, bids, T=T, budget=budget, beta_param=beta_param, seed=s),
        agent_factory=lambda s: UCB1NoBudgetAgent(valuation, bids, T=T, budget=budget, seed=s),
        opt_per_round=opt_u,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=100,
    )

    budgeted_res = run_trials(
        env_factory=lambda s: make_single_campaign_env(valuation, bids, T=T, budget=budget, beta_param=beta_param, seed=s),
        agent_factory=lambda s: BudgetedUCBAgent(valuation, bids, T=T, budget=budget, seed=s),
        opt_per_round=opt_u,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=100,
    )

    plot_regret_and_budget(
        {
            "UCB1 (ignoring budget)": ucb1_res,
            "Budgeted UCB-like": budgeted_res,
        },
        title=f"Requirement 1: Single Campaign Stochastic ({name}, $\\rho={rho:.2f}$, $T={T}$)",
        output_path=fig_path,
        use_pseudo_regret=True,
    )

    return {
        "regime": name,
        "rho": rho,
        "budget": budget,
        "opt_per_round_utility": opt_u,
        "opt_per_round_cost": opt_c,
        "opt_gamma": opt_gamma.tolist(),
        "UCB1NoBudget": {
            "final_pseudo_regret_mean": ucb1_res["final_pseudo_regret_mean"],
            "final_pseudo_regret_std": ucb1_res["final_pseudo_regret_std"],
            "final_pseudo_regret_se": ucb1_res["final_pseudo_regret_se"],
            "final_realized_regret_mean": ucb1_res["final_realized_regret_mean"],
            "final_realized_regret_std": ucb1_res["final_realized_regret_std"],
            "final_realized_regret_se": ucb1_res["final_realized_regret_se"],
            "final_cost_mean": ucb1_res["final_cost_mean"],
            "depletion_round_mean": ucb1_res["depletion_round_mean"],
        },
        "BudgetedUCB": {
            "final_pseudo_regret_mean": budgeted_res["final_pseudo_regret_mean"],
            "final_pseudo_regret_std": budgeted_res["final_pseudo_regret_std"],
            "final_pseudo_regret_se": budgeted_res["final_pseudo_regret_se"],
            "final_realized_regret_mean": budgeted_res["final_realized_regret_mean"],
            "final_realized_regret_std": budgeted_res["final_realized_regret_std"],
            "final_realized_regret_se": budgeted_res["final_realized_regret_se"],
            "final_cost_mean": budgeted_res["final_cost_mean"],
            "depletion_round_mean": budgeted_res["depletion_round_mean"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    valuation = 0.85
    bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    beta_param = (2.0, 3.0)
    T = 20_000
    n_trials = 15

    fig_dir = PROJECT_ROOT / "results" / "figures"
    tight = run_regime(
        "Tight Budget", 0.15, T, n_trials, valuation, bids, beta_param, fig_dir / "req1_tight_budget.png"
    )
    loose = run_regime(
        "Loose Budget", 0.35, T, n_trials, valuation, bids, beta_param, fig_dir / "req1_loose_budget.png"
    )

    summary = {"T": T, "n_trials": n_trials, "tight": tight, "loose": loose, "elapsed_sec": time.perf_counter() - t0}
    out_json = PROJECT_ROOT / "results" / "req1_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
