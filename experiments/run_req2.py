"""Run Requirement 2 experiments: Multiple campaigns + conflict graph, stochastic environment."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req2_comb_ucb import BudgetedCombinatorialUCBAgent, CombUCBNoBudgetAgent
from src.clairvoyants import CompactConflictGraphLP
from src.conflict_graph import ConflictGraph
from src.environments import MultiCampaignAuctionEnv
from src.runner import plot_conflict_graph, plot_regret_and_budget, run_trials


def main() -> None:
    t0 = time.perf_counter()
    valuations = np.array([0.90, 0.85, 0.80, 0.95, 0.75])
    bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    beta_params = [(2.0, 3.0), (3.0, 2.0), (2.0, 4.0), (4.0, 2.0), (2.0, 2.0)]
    edges = [(0, 1), (1, 2), (0, 2), (3, 4)]
    cg = ConflictGraph(5, edges)

    T = 20_000
    n_trials = 10
    rho_tight = 0.22
    budget_tight = rho_tight * T
    rho_loose = 0.90
    budget_loose = rho_loose * T

    fig_dir = PROJECT_ROOT / "results" / "figures"
    plot_conflict_graph(cg, valuations, fig_dir / "req2_conflict_graph.png")

    # Tight budget, independent competing bids
    ref_env = MultiCampaignAuctionEnv(
        valuations, bids, cg, T=T, budget=budget_tight, beta_params=beta_params, corr=0.0, seed=0
    )
    true_f, true_c = ref_env.true_expected_rewards_and_costs()
    lp = CompactConflictGraphLP(cg, len(bids))
    y_opt, z_opt, opt_u_tight, opt_c_tight = lp.solve(true_f, true_c, rho_tight)
    _, _, opt_u_loose, opt_c_loose = lp.solve(true_f, true_c, rho_loose)

    no_budget_res = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget_tight, beta_params=beta_params, corr=0.0, seed=s
        ),
        agent_factory=lambda s: CombUCBNoBudgetAgent(
            valuations, bids, cg, T=T, budget=budget_tight, seed=s
        ),
        opt_per_round=opt_u_tight,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=200,
    )

    comb_budgeted_indep = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget_tight, beta_params=beta_params, corr=0.0, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget_tight, seed=s
        ),
        opt_per_round=opt_u_tight,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=200,
    )

    comb_budgeted_paced = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget_tight, beta_params=beta_params, corr=0.0, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget_tight, adaptive_rho=True, seed=s
        ),
        opt_per_round=opt_u_tight,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=200,
    )

    comb_budgeted_corr = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget_tight, beta_params=beta_params, corr=0.6, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget_tight, seed=s
        ),
        opt_per_round=opt_u_tight,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=200,
    )

    comb_budgeted_loose = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget_loose, beta_params=beta_params, corr=0.0, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget_loose, seed=s
        ),
        opt_per_round=opt_u_loose,
        true_expected_f=true_f,
        n_trials=n_trials,
        base_seed=300,
    )

    plot_regret_and_budget(
        {
            "Comb-UCB (ignoring budget)": no_budget_res,
            "Budgeted Comb-UCB (fixed $\\rho$)": comb_budgeted_indep,
            "Budgeted Comb-UCB (adaptive $\\rho_t$)": comb_budgeted_paced,
        },
        title=f"Requirement 2: Multi-Campaign Stochastic ($N=5$, $\\rho={rho_tight:.2f}$, $T={T}$)",
        output_path=fig_dir / "req2_stochastic_regret.png",
        use_pseudo_regret=True,
    )

    plot_regret_and_budget(
        {
            "Independent bids ($\\mathrm{corr}=0.0$)": comb_budgeted_indep,
            "Correlated bids ($\\mathrm{corr}=0.6$)": comb_budgeted_corr,
        },
        title=f"Requirement 2: Joint Distribution Correlation Ablation ($\\rho={rho_tight:.2f}$, $T={T}$)",
        output_path=fig_dir / "req2_correlation_ablation.png",
        use_pseudo_regret=True,
    )

    def summarize(res: dict) -> dict:
        return {
            "final_pseudo_regret_mean": res["final_pseudo_regret_mean"],
            "final_pseudo_regret_std": res["final_pseudo_regret_std"],
            "final_pseudo_regret_se": res["final_pseudo_regret_se"],
            "final_realized_regret_mean": res["final_realized_regret_mean"],
            "final_realized_regret_std": res["final_realized_regret_std"],
            "final_realized_regret_se": res["final_realized_regret_se"],
            "final_cost_mean": res["final_cost_mean"],
            "final_cost_std": res["final_cost_std"],
            "depletion_round_mean": res["depletion_round_mean"],
        }

    summary = {
        "T": T,
        "n_trials": n_trials,
        "N": 5,
        "edges": edges,
        "maximal_independent_sets": [list(m) for m in cg.maximal_independent_sets()],
        "tight_budget": {
            "rho": rho_tight,
            "budget": budget_tight,
            "opt_per_round_utility": opt_u_tight,
            "opt_per_round_cost": opt_c_tight,
            "opt_y": y_opt.tolist(),
            "CombUCBNoBudget": summarize(no_budget_res),
            "BudgetedCombUCB_indep": summarize(comb_budgeted_indep),
            "BudgetedCombUCB_paced": summarize(comb_budgeted_paced),
            "BudgetedCombUCB_corr06": summarize(comb_budgeted_corr),
        },
        "loose_budget": {
            "rho": rho_loose,
            "budget": budget_loose,
            "opt_per_round_utility": opt_u_loose,
            "opt_per_round_cost": opt_c_loose,
            "BudgetedCombUCB_loose": summarize(comb_budgeted_loose),
        },
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_json = PROJECT_ROOT / "results" / "req2_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
