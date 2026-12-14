"""Run Requirement 3 experiments: Best-of-Both-Worlds Primal-Dual with multiple campaigns."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req2_comb_ucb import BudgetedCombinatorialUCBAgent
from src.agents.req3_primal_dual import PrimalDualCombinatorialAgent
from src.clairvoyants import CompactConflictGraphLP
from src.conflict_graph import ConflictGraph
from src.environments import (
    MultiCampaignAuctionEnv,
    make_adversarial_hard_env,
    make_highly_nonstationary_env,
)
from src.runner import (
    plot_lambda_trajectory,
    plot_regret_and_budget,
    plot_utility_and_competitive_ratio,
    run_trials,
)


def _summarize(res: dict) -> dict:
    return {
        "final_pseudo_regret_mean": res["final_pseudo_regret_mean"],
        "final_pseudo_regret_std": res["final_pseudo_regret_std"],
        "final_pseudo_regret_se": res["final_pseudo_regret_se"],
        "final_realized_regret_mean": res["final_realized_regret_mean"],
        "final_realized_regret_std": res["final_realized_regret_std"],
        "final_realized_regret_se": res["final_realized_regret_se"],
        "final_utility_mean": res["final_utility_mean"],
        "final_utility_std": res["final_utility_std"],
        "final_utility_se": res["final_utility_se"],
        "final_cost_mean": res["final_cost_mean"],
        "final_cost_std": res["final_cost_std"],
        "depletion_round_mean": res["depletion_round_mean"],
    }


def main() -> None:
    t0 = time.perf_counter()
    valuations = np.array([0.90, 0.85, 0.80, 0.95, 0.75])
    bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    beta_params = [(2.0, 3.0), (3.0, 2.0), (2.0, 4.0), (4.0, 2.0), (2.0, 2.0)]
    edges = [(0, 1), (1, 2), (0, 2), (3, 4)]
    cg = ConflictGraph(5, edges)
    lp = CompactConflictGraphLP(cg, len(bids))

    T = 20_000
    n_trials = 10
    rho = 0.22
    budget = rho * T
    fig_dir = PROJECT_ROOT / "results" / "figures"

    def trial_opt_a(env_obj) -> float:
        emp_f, emp_c = env_obj.empirical_rewards_and_costs()
        _, _, opt_u, _ = lp.solve(emp_f, emp_c, rho)
        return opt_u

    # 3A. Stochastic environment (Best-of-Both-Worlds check)
    stoch_ref = MultiCampaignAuctionEnv(
        valuations, bids, cg, T=T, budget=budget, beta_params=beta_params, seed=0
    )
    stoch_f, stoch_c = stoch_ref.true_expected_rewards_and_costs()
    _, _, stoch_opt_u, stoch_opt_c = lp.solve(stoch_f, stoch_c, rho)

    stoch_ucb = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget, beta_params=beta_params, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=stoch_opt_u,
        true_expected_f=stoch_f,
        n_trials=n_trials,
        base_seed=400,
        full_feedback=False,
    )
    stoch_pd = run_trials(
        env_factory=lambda s: MultiCampaignAuctionEnv(
            valuations, bids, cg, T=T, budget=budget, beta_params=beta_params, seed=s
        ),
        agent_factory=lambda s: PrimalDualCombinatorialAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=stoch_opt_u,
        true_expected_f=stoch_f,
        n_trials=n_trials,
        base_seed=400,
        full_feedback=True,
    )

    plot_regret_and_budget(
        {
            "Budgeted Comb-UCB (semi-bandit)": stoch_ucb,
            "Primal-Dual (full feedback)": stoch_pd,
        },
        title=f"Requirement 3A: Stochastic Best-of-Both-Worlds ($\\rho={rho:.2f}$, $T={T}$)",
        output_path=fig_dir / "req3_stochastic_bobw.png",
        use_pseudo_regret=True,
    )

    # 3B. Highly non-stationary environment (per-trial exact OPT^A)
    ns_ucb = run_trials(
        env_factory=lambda s: make_highly_nonstationary_env(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=0.0,
        true_expected_f=None,
        n_trials=n_trials,
        base_seed=500,
        full_feedback=False,
        per_trial_opt_fn=trial_opt_a,
    )
    ns_pd = run_trials(
        env_factory=lambda s: make_highly_nonstationary_env(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        agent_factory=lambda s: PrimalDualCombinatorialAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=0.0,
        true_expected_f=None,
        n_trials=n_trials,
        base_seed=500,
        full_feedback=True,
        per_trial_opt_fn=trial_opt_a,
    )

    plot_regret_and_budget(
        {
            "Budgeted Comb-UCB (semi-bandit)": ns_ucb,
            "Primal-Dual (full feedback)": ns_pd,
        },
        title=f"Requirement 3B: Highly Non-Stationary Environment (vs. per-trial $\\mathrm{{OPT}}^A$, $\\rho={rho:.2f}$, $T={T}$)",
        output_path=fig_dir / "req3_nonstationary_bobw.png",
        use_pseudo_regret=False,
    )

    # 3C. Classic BwK adversarial hard instance (late_good, per-trial exact OPT^A)
    adv_ucb = run_trials(
        env_factory=lambda s: make_adversarial_hard_env(
            valuations, bids, cg, T=T, budget=budget, mode="late_good", seed=s
        ),
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=0.0,
        true_expected_f=None,
        n_trials=n_trials,
        base_seed=600,
        full_feedback=False,
        per_trial_opt_fn=trial_opt_a,
    )
    adv_pd = run_trials(
        env_factory=lambda s: make_adversarial_hard_env(
            valuations, bids, cg, T=T, budget=budget, mode="late_good", seed=s
        ),
        agent_factory=lambda s: PrimalDualCombinatorialAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=0.0,
        true_expected_f=None,
        n_trials=n_trials,
        base_seed=600,
        full_feedback=True,
        per_trial_opt_fn=trial_opt_a,
    )

    c_max = cg.independence_number() * float(np.max(bids))
    comp_ratio = rho / c_max
    plot_utility_and_competitive_ratio(
        {
            "Primal-Dual (full feedback)": adv_pd,
            "Budgeted Comb-UCB (semi-bandit)": adv_ucb,
        },
        opt_cum=adv_pd["opt_cum"],
        competitive_ratio=comp_ratio,
        title=f"Requirement 3C: Adversarial Hard Instance ($\\mathrm{{late\\_good}}$, $\\rho={rho:.2f}$, $T={T}$)",
        output_path=fig_dir / "req3_adversarial_hard.png",
    )

    plot_lambda_trajectory(
        {
            "3A Stochastic": (stoch_pd["lambda_mean"], stoch_pd["lambda_std"]),
            "3B Highly Non-Stationary": (ns_pd["lambda_mean"], ns_pd["lambda_std"]),
            "3C Adversarial (late_good)": (adv_pd["lambda_mean"], adv_pd["lambda_std"]),
        },
        title="Requirement 3: Dual Multiplier $\\lambda_t$ Adaptation Across Regimes",
        output_path=fig_dir / "req3_dual_lambda.png",
    )

    summary = {
        "T": T,
        "n_trials": n_trials,
        "rho": rho,
        "budget": budget,
        "stochastic": {
            "opt_per_round_utility": stoch_opt_u,
            "opt_per_round_cost": stoch_opt_c,
            "BudgetedCombUCB": _summarize(stoch_ucb),
            "PrimalDual": _summarize(stoch_pd),
        },
        "highly_nonstationary": {
            "opt_A_per_round_utility_mean": ns_pd["opt_per_round"],
            "BudgetedCombUCB": _summarize(ns_ucb),
            "PrimalDual": _summarize(ns_pd),
        },
        "adversarial_hard_late_good": {
            "opt_A_per_round_utility_mean": adv_pd["opt_per_round"],
            "opt_A_total_utility_mean": adv_pd["opt_per_round"] * T,
            "normalized_competitive_ratio": comp_ratio,
            "competitive_target_utility": comp_ratio * adv_pd["opt_per_round"] * T,
            "BudgetedCombUCB": _summarize(adv_ucb),
            "PrimalDual": _summarize(adv_pd),
        },
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_json = PROJECT_ROOT / "results" / "req3_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
