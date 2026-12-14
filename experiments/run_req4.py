"""Run Requirement 4 experiments: Slightly non-stationary (piecewise-stationary) environments."""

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
from src.agents.req4_nonstationary import CUSUMCombUCBAgent, SlidingWindowCombUCBAgent
from src.clairvoyants import CompactConflictGraphLP, solve_joint_piecewise_lp
from src.conflict_graph import ConflictGraph
from src.environments import PiecewiseStationaryAuctionEnv
from src.runner import plot_cusum_detections, plot_regret_and_budget, run_trials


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


def _compute_cusum_diagnostics(
    reset_events: list[tuple[int, int, int, int]],
    phase_boundaries: list[int],
    n_trials: int,
) -> dict:
    false_alarms = sum(1 for (_tr, r_t, _c, _k) in reset_events if r_t < phase_boundaries[0])
    by_trial: dict[int, list[int]] = {tr: [] for tr in range(n_trials)}
    for tr, r_t, _c, _k in reset_events:
        by_trial[tr].append(r_t)

    delays: list[int] = []
    for tr in range(n_trials):
        rounds = sorted(by_trial[tr])
        for idx, pb in enumerate(phase_boundaries):
            next_pb = phase_boundaries[idx + 1] if idx + 1 < len(phase_boundaries) else 10**9
            hits = [r for r in rounds if pb <= r < next_pb]
            if hits:
                delays.append(hits[0] - pb)

    total_shifts = n_trials * len(phase_boundaries)
    return {
        "avg_resets_per_trial": len(reset_events) / max(n_trials, 1),
        "false_alarms_phase0_per_trial": false_alarms / max(n_trials, 1),
        "shift_detection_rate": len(delays) / max(total_shifts, 1),
        "mean_detection_delay_rounds": float(np.mean(delays)) if delays else None,
        "median_detection_delay_rounds": float(np.median(delays)) if delays else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    valuations = np.array([0.90, 0.85, 0.80, 0.95, 0.75])
    bids = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    edges = [(0, 1), (1, 2), (0, 2), (3, 4)]
    cg = ConflictGraph(5, edges)
    lp = CompactConflictGraphLP(cg, len(bids))

    phase_lengths = [5_000, 5_000, 5_000, 5_000]
    T = sum(phase_lengths)
    phase_boundaries = [5_000, 10_000, 15_000]
    n_trials = 10
    rho = 0.22
    budget = rho * T

    easy = (1.5, 5.0)
    hard = (6.0, 1.5)
    # Rotating optimal independent sets across the 4 phases: {0,3} -> {1,4} -> {2,3} -> {0,4}
    phase_beta_params = [
        [easy, hard, hard, easy, hard],
        [hard, easy, hard, hard, easy],
        [hard, hard, easy, easy, hard],
        [easy, hard, hard, hard, easy],
    ]

    ref_env = PiecewiseStationaryAuctionEnv(
        valuations, bids, cg, budget, phase_beta_params, phase_lengths, seed=0
    )
    opt_series, phase_opts = ref_env.per_phase_clairvoyant_series(lp, rho)
    phase_fc = ref_env.phase_true_rewards_and_costs()
    joint_opt = solve_joint_piecewise_lp(phase_fc, phase_lengths, cg, budget)
    emp_f, emp_c = ref_env.empirical_rewards_and_costs()
    _, _, fixed_opt_u, _ = lp.solve(emp_f, emp_c, rho)

    true_f_3d = np.concatenate(
        [np.repeat(f_p[None, :, :], length, axis=0) for (f_p, _), length in zip(phase_fc, phase_lengths)],
        axis=0,
    )

    def make_env(seed: int) -> PiecewiseStationaryAuctionEnv:
        return PiecewiseStationaryAuctionEnv(
            valuations, bids, cg, budget, phase_beta_params, phase_lengths, seed=seed
        )

    stationary_ucb = run_trials(
        env_factory=make_env,
        agent_factory=lambda s: BudgetedCombinatorialUCBAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=opt_series,
        true_expected_f=true_f_3d,
        n_trials=n_trials,
        base_seed=700,
        full_feedback=False,
    )

    sw_ucb = run_trials(
        env_factory=make_env,
        agent_factory=lambda s: SlidingWindowCombUCBAgent(
            valuations, bids, cg, T=T, budget=budget, window_size=600, adaptive_rho=False, seed=s
        ),
        opt_per_round=opt_series,
        true_expected_f=true_f_3d,
        n_trials=n_trials,
        base_seed=700,
        full_feedback=False,
    )

    sw_ucb_paced = run_trials(
        env_factory=make_env,
        agent_factory=lambda s: SlidingWindowCombUCBAgent(
            valuations, bids, cg, T=T, budget=budget, window_size=600, adaptive_rho=True, seed=s
        ),
        opt_per_round=opt_series,
        true_expected_f=true_f_3d,
        n_trials=n_trials,
        base_seed=700,
        full_feedback=False,
    )

    cusum_ucb = run_trials(
        env_factory=make_env,
        agent_factory=lambda s: CUSUMCombUCBAgent(
            valuations, bids, cg, T=T, budget=budget, M=50, eps=0.12, h=8.0, alpha=0.05, seed=s
        ),
        opt_per_round=opt_series,
        true_expected_f=true_f_3d,
        n_trials=n_trials,
        base_seed=700,
        full_feedback=False,
    )

    primal_dual = run_trials(
        env_factory=make_env,
        agent_factory=lambda s: PrimalDualCombinatorialAgent(
            valuations, bids, cg, T=T, budget=budget, seed=s
        ),
        opt_per_round=opt_series,
        true_expected_f=true_f_3d,
        n_trials=n_trials,
        base_seed=700,
        full_feedback=True,
    )

    fig_dir = PROJECT_ROOT / "results" / "figures"
    plot_regret_and_budget(
        {
            "Stationary Comb-UCB (semi-bandit)": stationary_ucb,
            "SW-Comb-UCB (fixed $\\rho$)": sw_ucb,
            "SW-Comb-UCB (adaptive $\\rho_t$)": sw_ucb_paced,
            "CUSUM-Comb-UCB (semi-bandit)": cusum_ucb,
            "Primal-Dual (full feedback)": primal_dual,
        },
        title=f"Requirement 4: Piecewise-Stationary Comparison (vs. Per-Phase OPT, $\\rho={rho:.2f}$, $T={T}$)",
        output_path=fig_dir / "req4_nonstationary_comparison.png",
        use_pseudo_regret=True,
        phase_boundaries=phase_boundaries,
    )

    plot_cusum_detections(
        cusum_ucb["reset_events"],
        T=T,
        phase_boundaries=phase_boundaries,
        n_trials=n_trials,
        output_path=fig_dir / "req4_cusum_detections.png",
    )

    cusum_diag = _compute_cusum_diagnostics(cusum_ucb["reset_events"], phase_boundaries, n_trials)
    summary = {
        "T": T,
        "phase_lengths": phase_lengths,
        "n_trials": n_trials,
        "rho": rho,
        "budget": budget,
        "per_phase_fixed_rho_opt": phase_opts,
        "mean_per_phase_opt_per_round": float(np.mean(opt_series)),
        "per_phase_total_utility": float(np.sum(opt_series)),
        "joint_dynamic_opt": joint_opt,
        "fixed_policy_opt_A_per_round": fixed_opt_u,
        "fixed_policy_opt_A_total_utility": fixed_opt_u * T,
        "StationaryCombUCB": _summarize(stationary_ucb),
        "SWCombUCB_fixed_rho": _summarize(sw_ucb),
        "SWCombUCB_paced": _summarize(sw_ucb_paced),
        "CUSUMCombUCB": {
            **_summarize(cusum_ucb),
            **cusum_diag,
        },
        "PrimalDual_full_feedback": {
            **_summarize(primal_dual),
            "regret_vs_fixed_OPT_A": fixed_opt_u * T - primal_dual["final_utility_mean"],
        },
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_json = PROJECT_ROOT / "results" / "req4_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
