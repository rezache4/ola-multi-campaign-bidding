"""Shared multi-trial experiment runner and publication-quality plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .conflict_graph import ConflictGraph


def run_trials(
    env_factory: Callable[[int], object],
    agent_factory: Callable[[int], object],
    opt_per_round: float | np.ndarray,
    true_expected_f: np.ndarray | None,
    n_trials: int,
    base_seed: int = 42,
    full_feedback: bool = False,
    per_trial_opt_fn: Callable[[object], float] | None = None,
) -> dict:
    """Run ``n_trials`` independent seeded rollouts and aggregate trajectories."""
    sample_env = env_factory(base_seed)
    T = sample_env.T
    budget = sample_env.budget

    realized_regrets = np.zeros((n_trials, T), dtype=float)
    pseudo_regrets = np.zeros((n_trials, T), dtype=float)
    cum_utilities = np.zeros((n_trials, T), dtype=float)
    cum_costs = np.zeros((n_trials, T), dtype=float)
    depletion_rounds = np.full(n_trials, T, dtype=int)
    per_trial_opts = np.zeros(n_trials, dtype=float)
    all_reset_events: list[tuple[int, int, int, int]] = []
    lambda_histories: list[np.ndarray] = []

    if np.ndim(opt_per_round) == 0:
        base_opt_cum = float(opt_per_round) * np.arange(1, T + 1, dtype=float)
        opt_summary = float(opt_per_round)
    else:
        opt_arr = np.asarray(opt_per_round, dtype=float)
        if opt_arr.shape != (T,):
            raise ValueError(f"Expected opt_per_round of shape {(T,)}, got {opt_arr.shape}.")
        base_opt_cum = np.cumsum(opt_arr)
        opt_summary = float(np.mean(opt_arr))

    for trial in range(n_trials):
        env_seed = base_seed + trial
        agent_seed = base_seed + 10_000 + trial
        env = env_factory(env_seed)
        agent = agent_factory(agent_seed)

        if per_trial_opt_fn is not None:
            trial_opt_rate = float(per_trial_opt_fn(env))
            opt_cum_trial = trial_opt_rate * np.arange(1, T + 1, dtype=float)
            per_trial_opts[trial] = trial_opt_rate
        else:
            opt_cum_trial = base_opt_cum
            per_trial_opts[trial] = opt_summary

        trial_realized_u = np.zeros(T, dtype=float)
        trial_expected_u = np.zeros(T, dtype=float)
        trial_costs = np.zeros(T, dtype=float)
        depleted_at = T
        camp_idx = np.arange(env.N)

        for t in range(T):
            bid_indices = agent.act()
            if depleted_at == T and getattr(agent, "depleted", False):
                depleted_at = t
            step_res = env.step(bid_indices, full_feedback=full_feedback)
            agent.update(bid_indices, step_res)

            trial_realized_u[t] = step_res["total_utility"]
            if true_expected_f is None:
                trial_expected_u[t] = step_res["total_utility"]
            elif true_expected_f.ndim == 2:
                trial_expected_u[t] = float(np.sum(true_expected_f[camp_idx, bid_indices]))
            elif true_expected_f.ndim == 3:
                trial_expected_u[t] = float(np.sum(true_expected_f[t, camp_idx, bid_indices]))
            else:
                raise ValueError("true_expected_f must be 2D, 3D, or None.")

            trial_costs[t] = step_res["total_cost"]

        cum_u = np.cumsum(trial_realized_u)
        cum_exp_u = np.cumsum(trial_expected_u)
        cum_c = np.cumsum(trial_costs)

        if np.any(cum_c > budget + 1e-9):
            raise AssertionError(
                f"Budget violation in trial {trial}: spent {cum_c[-1]:.4f} > {budget:.4f}"
            )

        cum_utilities[trial] = cum_u
        cum_costs[trial] = cum_c
        realized_regrets[trial] = opt_cum_trial - cum_u
        pseudo_regrets[trial] = opt_cum_trial - cum_exp_u
        depletion_rounds[trial] = depleted_at

        if hasattr(agent, "reset_events"):
            for r_t, camp, bid_k in agent.reset_events:
                all_reset_events.append((trial, int(r_t), int(camp), int(bid_k)))
        if hasattr(agent, "lambda_history") and len(agent.lambda_history) == T:
            lambda_histories.append(np.asarray(agent.lambda_history, dtype=float))

    mean_opt_cum = (
        float(np.mean(per_trial_opts)) * np.arange(1, T + 1, dtype=float)
        if per_trial_opt_fn is not None
        else base_opt_cum
    )
    sqrt_n = float(np.sqrt(n_trials))
    lambda_arr = np.stack(lambda_histories, axis=0) if lambda_histories else None

    return {
        "T": T,
        "budget": budget,
        "opt_per_round": float(np.mean(per_trial_opts)),
        "opt_cum": mean_opt_cum,
        "n_trials": n_trials,
        "realized_regret_mean": realized_regrets.mean(axis=0),
        "realized_regret_std": realized_regrets.std(axis=0),
        "pseudo_regret_mean": pseudo_regrets.mean(axis=0),
        "pseudo_regret_std": pseudo_regrets.std(axis=0),
        "cum_utility_mean": cum_utilities.mean(axis=0),
        "cum_utility_std": cum_utilities.std(axis=0),
        "cum_cost_mean": cum_costs.mean(axis=0),
        "cum_cost_std": cum_costs.std(axis=0),
        "depletion_round_mean": float(depletion_rounds.mean()),
        "depletion_round_std": float(depletion_rounds.std()),
        "final_realized_regret_mean": float(realized_regrets[:, -1].mean()),
        "final_realized_regret_std": float(realized_regrets[:, -1].std()),
        "final_realized_regret_se": float(realized_regrets[:, -1].std() / sqrt_n),
        "final_pseudo_regret_mean": float(pseudo_regrets[:, -1].mean()),
        "final_pseudo_regret_std": float(pseudo_regrets[:, -1].std()),
        "final_pseudo_regret_se": float(pseudo_regrets[:, -1].std() / sqrt_n),
        "final_utility_mean": float(cum_utilities[:, -1].mean()),
        "final_utility_std": float(cum_utilities[:, -1].std()),
        "final_utility_se": float(cum_utilities[:, -1].std() / sqrt_n),
        "final_cost_mean": float(cum_costs[:, -1].mean()),
        "final_cost_std": float(cum_costs[:, -1].std()),
        "final_cost_se": float(cum_costs[:, -1].std() / sqrt_n),
        "reset_events": all_reset_events,
        "lambda_mean": lambda_arr.mean(axis=0) if lambda_arr is not None else None,
        "lambda_std": lambda_arr.std(axis=0) if lambda_arr is not None else None,
    }


def plot_regret_and_budget(
    results_by_label: dict[str, dict],
    title: str,
    output_path: str | Path,
    use_pseudo_regret: bool = True,
    phase_boundaries: Sequence[int] | None = None,
) -> None:
    """Plot 2-panel (Cumulative Regret + Cumulative Spend) with +/-1 std bands."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=200)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    ax_reg, ax_cost = axes
    any_res = next(iter(results_by_label.values()))
    T = any_res["T"]
    budget = any_res["budget"]
    rounds = np.arange(1, T + 1)

    mean_key = "pseudo_regret_mean" if use_pseudo_regret else "realized_regret_mean"
    std_key = "pseudo_regret_std" if use_pseudo_regret else "realized_regret_std"

    for idx, (label, res) in enumerate(results_by_label.items()):
        color = colors[idx % len(colors)]
        reg_m = res[mean_key]
        reg_s = res[std_key]
        ax_reg.plot(rounds, reg_m, label=label, color=color, linewidth=2.0)
        ax_reg.fill_between(rounds, reg_m - reg_s, reg_m + reg_s, color=color, alpha=0.16)

        cost_m = res["cum_cost_mean"]
        cost_s = res["cum_cost_std"]
        ax_cost.plot(rounds, cost_m, label=label, color=color, linewidth=2.0)
        ax_cost.fill_between(
            rounds, cost_m - cost_s, cost_m + cost_s, color=color, alpha=0.16
        )

    if phase_boundaries:
        for pb in phase_boundaries:
            ax_reg.axvline(pb, color="#555555", linestyle="--", linewidth=1.0, alpha=0.65)
            ax_cost.axvline(pb, color="#555555", linestyle="--", linewidth=1.0, alpha=0.65)

    ax_reg.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_reg.set_title("Cumulative Regret ($\\pm 1$ std)")
    ax_reg.set_xlabel("Round $t$")
    ax_reg.set_ylabel("Cumulative Regret")
    ax_reg.grid(alpha=0.3)
    ax_reg.legend(frameon=True, fontsize=8.5)

    ax_cost.axhline(budget, color="black", linestyle="--", linewidth=1.4, label=f"Budget $B={budget:.0f}$")
    ax_cost.plot(
        rounds,
        (budget / T) * rounds,
        color="gray",
        linestyle=":",
        linewidth=1.3,
        label=f"Target pace $\\rho t$ ($\\rho={budget / T:.2f}$)",
    )
    ax_cost.set_title("Cumulative Budget Consumption ($\\pm 1$ std)")
    ax_cost.set_xlabel("Round $t$")
    ax_cost.set_ylabel("Cumulative Spend")
    ax_cost.grid(alpha=0.3)
    ax_cost.legend(frameon=True, fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_utility_and_competitive_ratio(
    results_by_label: dict[str, dict],
    opt_cum: np.ndarray,
    competitive_ratio: float,
    title: str,
    output_path: str | Path,
) -> None:
    """Plot cumulative utility against T*OPT^A and (rho_tilde)*T*OPT^A + budget spend."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=200)
    colors = ["#2ca02c", "#d62728", "#1f77b4", "#9467bd"]

    ax_u, ax_cost = axes
    any_res = next(iter(results_by_label.values()))
    T = any_res["T"]
    budget = any_res["budget"]
    rounds = np.arange(1, T + 1)

    ax_u.plot(rounds, opt_cum, color="black", linestyle="--", linewidth=1.5, label="$t \\cdot \\mathrm{OPT}^A$")
    ax_u.plot(
        rounds,
        competitive_ratio * opt_cum,
        color="#555555",
        linestyle="-.",
        linewidth=1.6,
        label=f"$\\tilde{{\\rho}}\\, t \\cdot \\mathrm{{OPT}}^A$ ($\\tilde{{\\rho}}={competitive_ratio:.3f}$)",
    )

    for idx, (label, res) in enumerate(results_by_label.items()):
        color = colors[idx % len(colors)]
        u_m = res["cum_utility_mean"]
        u_s = res["cum_utility_std"]
        ax_u.plot(rounds, u_m, label=label, color=color, linewidth=2.1)
        ax_u.fill_between(rounds, u_m - u_s, u_m + u_s, color=color, alpha=0.18)

        c_m = res["cum_cost_mean"]
        c_s = res["cum_cost_std"]
        ax_cost.plot(rounds, c_m, label=label, color=color, linewidth=2.1)
        ax_cost.fill_between(rounds, c_m - c_s, c_m + c_s, color=color, alpha=0.18)

    ax_u.axvline(T // 2, color="#888888", linestyle=":", linewidth=1.2, label="Adversarial shift $t=T/2$")
    ax_u.set_title("Cumulative Utility vs. Competitive Lower Bound")
    ax_u.set_xlabel("Round $t$")
    ax_u.set_ylabel("Cumulative Utility")
    ax_u.grid(alpha=0.3)
    ax_u.legend(frameon=True, fontsize=8.5)

    ax_cost.axvline(T // 2, color="#888888", linestyle=":", linewidth=1.2)
    ax_cost.axhline(budget, color="black", linestyle="--", linewidth=1.4, label=f"Budget $B={budget:.0f}$")
    ax_cost.set_title("Cumulative Budget Consumption")
    ax_cost.set_xlabel("Round $t$")
    ax_cost.set_ylabel("Cumulative Spend")
    ax_cost.grid(alpha=0.3)
    ax_cost.legend(frameon=True, fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_cusum_detections(
    reset_events: list[tuple[int, int, int, int]],
    T: int,
    phase_boundaries: Sequence[int],
    n_trials: int,
    output_path: str | Path,
) -> None:
    """Plot histogram of CUSUM change-detection reset rounds across trials."""
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=200)
    reset_rounds = [r_t for (_trial, r_t, _c, _k) in reset_events]
    bins = np.linspace(0, T, 41)

    if reset_rounds:
        weights = np.ones(len(reset_rounds)) / max(n_trials, 1)
        ax.hist(reset_rounds, bins=bins, weights=weights, color="#2ca02c", edgecolor="white", alpha=0.85)

    for idx, pb in enumerate(phase_boundaries):
        ax.axvline(
            pb,
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label="True phase change" if idx == 0 else None,
        )

    ax.set_title("CUSUM Change-Detector Reset Timing (Mean Resets per Trial)")
    ax.set_xlabel("Round $t$")
    ax.set_ylabel("Avg Resets / Trial / Bin")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_trajectory(
    lambda_by_label: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    output_path: str | Path,
) -> None:
    """Plot dual pacing multiplier lambda_t trajectories (+/-1 std) across environments."""
    fig, ax = plt.subplots(figsize=(8.8, 3.9), dpi=200)
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (label, (lam_m, lam_s)) in enumerate(lambda_by_label.items()):
        color = colors[idx % len(colors)]
        rounds = np.arange(1, len(lam_m) + 1)
        ax.plot(rounds, lam_m, label=label, color=color, linewidth=1.9)
        ax.fill_between(rounds, lam_m - lam_s, lam_m + lam_s, color=color, alpha=0.16)

    ax.set_title(title)
    ax.set_xlabel("Round $t$")
    ax.set_ylabel("Dual Multiplier $\\lambda_t$")
    ax.grid(alpha=0.3)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_panel(
    scaling_results: dict[str, dict],
    output_path: str | Path,
) -> None:
    """Plot 2-panel horizon scaling: log-log Cumulative Regret + Depletion Fraction t_dep / T."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=200)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    markers = ["o", "s", "^"]
    ax_log, ax_dep = axes

    for idx, (label, data) in enumerate(scaling_results.items()):
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        Ts = np.asarray(data["T_values"], dtype=float)
        regs = np.asarray(data["regret_mean"], dtype=float)
        reg_se = np.asarray(data["regret_se"], dtype=float)
        dep_frac = np.asarray(data["depletion_frac_mean"], dtype=float)
        slope = data["loglog_slope"]

        ax_log.errorbar(
            Ts,
            regs,
            yerr=reg_se,
            label=f"{label} (slope $\\hat{{\\beta}}={slope:.2f}$)",
            color=color,
            marker=marker,
            linewidth=2.0,
            capsize=3.5,
        )
        ax_dep.plot(
            Ts,
            dep_frac,
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
        )

    first_data = next(iter(scaling_results.values()))
    Ts_ref = np.asarray(first_data["T_values"], dtype=float)
    anchor = np.asarray(first_data["regret_mean"], dtype=float)[0]
    ref_sqrt = anchor * np.sqrt(Ts_ref / Ts_ref[0])
    ax_log.plot(Ts_ref, ref_sqrt, color="gray", linestyle="--", linewidth=1.3, label="$O(\\sqrt{T})$ reference")

    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    ax_log.set_title("Log-Log Regret Scaling ($\\pm 1$ SE)")
    ax_log.set_xlabel("Horizon $T$")
    ax_log.set_ylabel("Final Cumulative Pseudo-Regret $R_T$")
    ax_log.grid(True, which="both", alpha=0.28)
    ax_log.legend(frameon=True, fontsize=8.5)

    ax_dep.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Full horizon ($t_{\\mathrm{dep}}/T=1$)")
    ax_dep.set_xscale("log")
    ax_dep.set_ylim(0.65, 1.04)
    ax_dep.set_title("Active Horizon Fraction $t_{\\mathrm{dep}} / T$")
    ax_dep.set_xlabel("Horizon $T$")
    ax_dep.set_ylabel("$t_{\\mathrm{dep}} / T$")
    ax_dep.grid(True, which="both", alpha=0.28)
    ax_dep.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Empirical Sublinear Scaling Across Horizon $T \\in \\{5\\mathrm{k}, 10\\mathrm{k}, 20\\mathrm{k}, 40\\mathrm{k}\\}$",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_conflict_graph(
    conflict_graph: ConflictGraph,
    valuations: np.ndarray,
    output_path: str | Path,
) -> None:
    """Save a clean visual diagram of the campaign conflict graph."""
    G = conflict_graph.to_networkx()
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=200)

    if conflict_graph.n_campaigns == 5 and set(conflict_graph.edges) == {(0, 1), (0, 2), (1, 2), (3, 4)}:
        pos = {
            0: (-1.1, 0.75),
            1: (-1.75, -0.55),
            2: (-0.45, -0.55),
            3: (1.05, 0.55),
            4: (1.05, -0.55),
        }
    else:
        pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_edges(G, pos, ax=ax, width=2.4, edge_color="#d62728", alpha=0.85)
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=1550,
        node_color="#e8f1fa",
        edgecolors="#1f77b4",
        linewidths=2.2,
    )
    labels = {i: f"C{i}\n$v={valuations[i]:.2f}$" for i in range(conflict_graph.n_campaigns)}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=9.5, font_weight="bold")

    max_sets = conflict_graph.maximal_independent_sets()
    sets_str = ", ".join("{" + ",".join(str(x) for x in s) + "}" for s in max_sets)
    ax.set_title(
        f"Campaign Conflict Graph ($N={conflict_graph.n_campaigns}$, $\\alpha(G)={conflict_graph.independence_number()}$)\n"
        f"Maximal Independent Sets: {sets_str}",
        fontsize=10.5,
    )
    ax.axis("off")
    ax.set_xlim(-2.3, 1.8)
    ax.set_ylim(-1.1, 1.25)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
