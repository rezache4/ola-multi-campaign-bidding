"""Robustness checks for Requirements 1-4, on seeds not used in the main experiments.

A. Confidence radius: calibrated sqrt(0.5 ln t / N) vs. textbook UCB1 sqrt(2 ln t / N).
B. Requirement 4 with equalised conditions: every algorithm is scored against the same three
   clairvoyants, and the sliding-window / CUSUM agents are also run with the full feedback
   that the primal-dual method receives.
C. Replication: headline results of Requirements 1-4 on fresh seeds.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.req1_single import BudgetedUCBAgent, UCB1NoBudgetAgent
from src.agents.req2_comb_ucb import BudgetedCombinatorialUCBAgent, CombUCBNoBudgetAgent
from src.agents.req3_primal_dual import PrimalDualCombinatorialAgent
from src.agents.req4_nonstationary import CUSUMCombUCBAgent, SlidingWindowCombUCBAgent
from src.clairvoyants import (
    CompactConflictGraphLP,
    solve_joint_piecewise_lp,
    solve_single_campaign_lp,
)
from src.conflict_graph import ConflictGraph
from src.environments import (
    MultiCampaignAuctionEnv,
    PiecewiseStationaryAuctionEnv,
    make_adversarial_hard_env,
    make_highly_nonstationary_env,
    make_single_campaign_env,
)
from src.runner import run_trials

T = 20_000
BIDS = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
VALS = np.array([0.90, 0.85, 0.80, 0.95, 0.75])
BETAS = [(2.0, 3.0), (3.0, 2.0), (2.0, 4.0), (4.0, 2.0), (2.0, 2.0)]
EDGES = [(0, 1), (1, 2), (0, 2), (3, 4)]
RHO = 0.22
BUDGET = RHO * T
EASY, HARD = (1.5, 5.0), (6.0, 1.5)
PHASES = [
    [EASY, HARD, HARD, EASY, HARD],
    [HARD, EASY, HARD, HARD, EASY],
    [HARD, HARD, EASY, EASY, HARD],
    [EASY, HARD, HARD, HARD, EASY],
]
PHASE_LENGTHS = [5_000] * 4
CALIBRATED, TEXTBOOK = 0.5, 2.0

# Main experiments use base seeds 100-700; these ranges are disjoint from them.
SEEDS = {"req1": 5100, "req2": 5200, "req3a": 5400, "req3b": 5500, "req3c": 5600, "req4": 5700}

MULTI_AGENTS = {
    "no_budget": (CombUCBNoBudgetAgent, {}),
    "fixed_rho": (BudgetedCombinatorialUCBAgent, {}),
    "paced": (BudgetedCombinatorialUCBAgent, {"adaptive_rho": True}),
    "sw_fixed": (SlidingWindowCombUCBAgent, {}),
    "sw_paced": (SlidingWindowCombUCBAgent, {"adaptive_rho": True}),
    "cusum_fixed": (CUSUMCombUCBAgent, {}),
    "cusum_paced": (CUSUMCombUCBAgent, {"adaptive_rho": True}),
    "sw_paced_full": (SlidingWindowCombUCBAgent, {"adaptive_rho": True, "full_feedback": True}),
    # Full feedback needs no forced exploration.
    "cusum_paced_full": (
        CUSUMCombUCBAgent,
        {"adaptive_rho": True, "full_feedback": True, "alpha": 0.0},
    ),
    "primal_dual": (PrimalDualCombinatorialAgent, {}),
}


def run_job(job: tuple[str, str, float]) -> tuple[tuple[str, str, float], dict]:
    """Run one (requirement, agent, confidence scale) cell."""
    req, name, scale = job
    cg = ConflictGraph(5, EDGES)
    lp = CompactConflictGraphLP(cg, len(BIDS))
    seed = SEEDS[req]

    if req == "req1":
        rho, v, beta = 0.15, 0.85, (2.0, 3.0)
        env = lambda s: make_single_campaign_env(v, BIDS, T=T, budget=rho * T, beta_param=beta, seed=s)
        true_f, true_c = env(0).true_expected_rewards_and_costs()
        _, opt_u, _ = solve_single_campaign_lp(true_f[0], true_c[0], rho)
        cls = UCB1NoBudgetAgent if name == "no_budget" else BudgetedUCBAgent
        res = run_trials(
            env, lambda s: cls(v, BIDS, T=T, budget=rho * T, conf_scale=scale, seed=s),
            opt_u, true_f, n_trials=15, base_seed=seed,
        )
    else:
        cls, kwargs = MULTI_AGENTS[name]
        kwargs = dict(kwargs)
        if cls is not PrimalDualCombinatorialAgent:
            kwargs["conf_scale"] = scale
        agent = lambda s: cls(VALS, BIDS, cg, T=T, budget=BUDGET, seed=s, **kwargs)
        common = {
            "n_trials": 10,
            "base_seed": seed,
            "full_feedback": name == "primal_dual" or name.endswith("_full"),
        }
        if req in ("req2", "req3a"):
            env = lambda s: MultiCampaignAuctionEnv(
                VALS, BIDS, cg, T=T, budget=BUDGET, beta_params=BETAS, seed=s
            )
            true_f, true_c = env(0).true_expected_rewards_and_costs()
            opt_u = lp.solve(true_f, true_c, RHO)[2]
            res = run_trials(env, agent, opt_u, true_f, **common)
        elif req in ("req3b", "req3c"):
            if req == "req3b":
                env = lambda s: make_highly_nonstationary_env(VALS, BIDS, cg, T=T, budget=BUDGET, seed=s)
            else:
                env = lambda s: make_adversarial_hard_env(
                    VALS, BIDS, cg, T=T, budget=BUDGET, mode="late_good", seed=s
                )
            opt_a = lambda e: lp.solve(*e.empirical_rewards_and_costs(), RHO)[2]
            res = run_trials(env, agent, 0.0, None, per_trial_opt_fn=opt_a, **common)
        else:
            env = lambda s: PiecewiseStationaryAuctionEnv(
                VALS, BIDS, cg, BUDGET, PHASES, PHASE_LENGTHS, seed=s
            )
            ref = env(0)
            opt_series, _ = ref.per_phase_clairvoyant_series(lp, RHO)
            true_f = np.concatenate(
                [np.repeat(f[None], n, axis=0) for (f, _), n in zip(ref.phase_true_rewards_and_costs(), PHASE_LENGTHS)]
            )
            res = run_trials(env, agent, opt_series, true_f, **common)

    out = {
        "regret_mean": res["final_pseudo_regret_mean"],
        "regret_se": res["final_pseudo_regret_se"],
        "utility_mean": res["final_utility_mean"],
        "utility_se": res["final_utility_se"],
        "cost_mean": res["final_cost_mean"],
        "depletion_round_mean": res["depletion_round_mean"],
    }
    curve = res["pseudo_regret_mean"][::50] if req == "req4" else None
    return job, {"summary": out, "curve": curve}


def req4_benchmarks() -> dict[str, float]:
    """Total clairvoyant utilities, from the true distributions (no sampling noise)."""
    cg = ConflictGraph(5, EDGES)
    lp = CompactConflictGraphLP(cg, len(BIDS))
    ref = PiecewiseStationaryAuctionEnv(VALS, BIDS, cg, BUDGET, PHASES, PHASE_LENGTHS, seed=0)
    fc = ref.phase_true_rewards_and_costs()
    mean_f = np.mean([f for f, _ in fc], axis=0)
    mean_c = np.mean([c for _, c in fc], axis=0)
    return {
        "joint_dynamic": float(solve_joint_piecewise_lp(fc, PHASE_LENGTHS, cg, BUDGET)["total_utility"]),
        "per_phase": float(np.sum(ref.per_phase_clairvoyant_series(lp, RHO)[0])),
        "best_fixed": float(lp.solve(mean_f, mean_c, RHO)[2] * T),
    }


def plot_radius(cells: list[tuple[str, dict, dict]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=200)
    x, w = np.arange(len(cells)), 0.38
    for off, idx, label, color in (
        (-w / 2, 1, "Calibrated  $\\sqrt{0.5\\,\\ln t/N}$", "#1f77b4"),
        (w / 2, 2, "Textbook UCB1  $\\sqrt{2\\,\\ln t/N}$", "#ff7f0e"),
    ):
        means = [c[idx]["regret_mean"] for c in cells]
        bars = ax.bar(x + off, means, w, yerr=[c[idx]["regret_se"] for c in cells], capsize=3, label=label, color=color)
        ax.bar_label(bars, labels=[f"{m:.0f}" for m in means], fontsize=8, padding=2)
    ax.set_xticks(x, [c[0] for c in cells], fontsize=8.5)
    ax.set_ylabel("Final pseudo-regret ($\\pm 1$ SE)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_feedback(curves: dict[str, np.ndarray], path: Path) -> None:
    styles = {
        "sw_paced": ("SW, paced (semi-bandit)", "#2ca02c", "--"),
        "cusum_paced": ("CUSUM, paced (semi-bandit)", "#9467bd", "--"),
        "sw_paced_full": ("SW, paced (full feedback)", "#2ca02c", "-"),
        "cusum_paced_full": ("CUSUM, paced (full feedback)", "#9467bd", "-"),
        "primal_dual": ("Primal-dual (full feedback)", "#ff7f0e", "-"),
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=200)
    for name, (label, color, ls) in styles.items():
        ax.plot(np.arange(len(curves[name])) * 50 + 1, curves[name], ls=ls, color=color, lw=2, label=label)
    for b in np.cumsum(PHASE_LENGTHS)[:-1]:
        ax.axvline(b, color="#555555", ls=":", lw=1)
    ax.set_xlabel("Round $t$")
    ax.set_ylabel("Regret vs. per-phase optimum")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    jobs = [("req1", a, s) for a in ("no_budget", "budgeted") for s in (CALIBRATED, TEXTBOOK)]
    jobs += [("req2", a, s) for a in ("no_budget", "fixed_rho", "paced") for s in (CALIBRATED, TEXTBOOK)]
    jobs += [(r, a, CALIBRATED) for r in ("req3a", "req3b", "req3c") for a in ("fixed_rho", "primal_dual")]
    jobs += [
        ("req4", a, s)
        for a in ("sw_fixed", "sw_paced", "cusum_fixed", "cusum_paced")
        for s in (CALIBRATED, TEXTBOOK)
    ]
    jobs += [("req4", a, CALIBRATED) for a in ("fixed_rho", "sw_paced_full", "cusum_paced_full", "primal_dual")]

    with ProcessPoolExecutor(max_workers=min(7, os.cpu_count() or 1)) as pool:
        results = dict(pool.map(run_job, jobs))

    def cell(req: str, agent: str, scale: float = CALIBRATED) -> dict:
        return results[(req, agent, scale)]["summary"]

    benchmarks = req4_benchmarks()
    for (req, _, _), value in results.items():
        if req == "req4":
            s = value["summary"]
            s["regret_vs"] = {k: b - s["utility_mean"] for k, b in benchmarks.items()}

    summary: dict = {"T": T, "base_seeds": SEEDS, "req4_benchmarks": benchmarks, "cells": {}}
    for (req, agent, scale), value in results.items():
        summary["cells"].setdefault(req, {}).setdefault(agent, {})[f"conf_scale_{scale}"] = value["summary"]
    summary["elapsed_sec"] = time.perf_counter() - t0

    fig_dir = PROJECT_ROOT / "results" / "figures"
    plot_radius(
        [
            (label, cell(r, a), cell(r, a, TEXTBOOK))
            for label, r, a in (
                ("Req 1\nBudgeted UCB", "req1", "budgeted"),
                ("Req 2\nfixed $\\rho$", "req2", "fixed_rho"),
                ("Req 2\nadaptive $\\rho_t$", "req2", "paced"),
                ("Req 4\nSW, paced", "req4", "sw_paced"),
                ("Req 4\nCUSUM, fixed $\\rho$", "req4", "cusum_fixed"),
                ("Req 4\nCUSUM, paced", "req4", "cusum_paced"),
            )
        ],
        fig_dir / "robustness_radius.png",
    )
    plot_feedback(
        {a: v["curve"] for (r, a, s), v in results.items() if r == "req4" and s == CALIBRATED},
        fig_dir / "robustness_req4_feedback.png",
    )
    (PROJECT_ROOT / "results" / "robustness_summary.json").write_text(json.dumps(summary, indent=2))

    print("Req 4 benchmarks:", {k: round(v, 1) for k, v in benchmarks.items()})
    for (req, agent, scale), value in results.items():
        s = value["summary"]
        print(
            f"{req:6s} {agent:17s} c={scale}: regret {s['regret_mean']:8.1f} +- {s['regret_se']:6.1f}"
            f"  utility {s['utility_mean']:8.1f}  spend {s['cost_mean']:7.1f}  t_dep {s['depletion_round_mean']:.0f}"
        )


if __name__ == "__main__":
    main()
