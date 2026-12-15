"""Ablations behind the 'unexpected findings' slide, on the seeds of the main experiments.

1. Sliding-window Comb-UCB (Req 4) without monotone bounds and/or without adaptive pacing.
2. Primal-dual (Req 3A) with the loose multiplier cap F_max / rho and/or an unscaled Hedge step.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_robustness import BETAS, BIDS, BUDGET, EDGES, PHASE_LENGTHS, PHASES, RHO, T, VALS
from src.agents.req3_primal_dual import PrimalDualCombinatorialAgent
from src.agents.req4_nonstationary import SlidingWindowCombUCBAgent
from src.clairvoyants import CompactConflictGraphLP
from src.conflict_graph import ConflictGraph
from src.environments import MultiCampaignAuctionEnv, PiecewiseStationaryAuctionEnv
from src.runner import run_trials


class SWNoMonotone(SlidingWindowCombUCBAgent):
    """Sliding window with plain per-arm bounds: an arm absent from the window gets c_LCB = 0."""

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        counts = self.pull_counts[:, 1:]
        seen = counts > 0
        n = np.maximum(counts, 1)
        p_hat = self.win_counts[:, 1:] / n
        rad = np.sqrt(self.conf_scale * np.log(max(min(self.t, self.W), 2)) / n)
        p_ucb = np.where(seen, np.minimum(1.0, p_hat + rad), 1.0)
        p_lcb = np.where(seen, np.maximum(0.0, p_hat - rad), 0.0)
        margins = self.valuations[:, None] - self.bids[None, 1:]
        f_ucb = np.zeros((self.N, self.K))
        c_lcb = np.zeros((self.N, self.K))
        f_ucb[:, 1:] = np.where(margins >= 0.0, margins * p_ucb, margins * p_lcb)
        c_lcb[:, 1:] = self.bids[None, 1:] * p_lcb
        return f_ucb, c_lcb


class PDLooseCap(PrimalDualCombinatorialAgent):
    """Primal-dual with the generic cap lambda_max = F_max / rho."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lambda_max = self.alpha_g * self.max_val / self.rho
        self.dual_eta = self.lambda_max / (self.max_round_cost * np.sqrt(self.T))
        self._camp_range = self.max_val + (1.0 + self.lambda_max) * self.max_bid


JOBS = {
    "sw_plain_bounds_fixed_rho": (SWNoMonotone, {}),
    "sw_plain_bounds_paced": (SWNoMonotone, {"adaptive_rho": True}),
    "sw_monotone_fixed_rho": (SlidingWindowCombUCBAgent, {}),
    "sw_monotone_paced": (SlidingWindowCombUCBAgent, {"adaptive_rho": True}),
    "pd_loose_cap_eta1": (PDLooseCap, {"primal_eta_scale": 1.0}),
    "pd_loose_cap_eta4": (PDLooseCap, {}),
    "pd_tight_cap_eta1": (PrimalDualCombinatorialAgent, {"primal_eta_scale": 1.0}),
    "pd_tight_cap_eta4": (PrimalDualCombinatorialAgent, {}),
}


def run_job(name: str) -> tuple[str, dict]:
    cls, kwargs = JOBS[name]
    cg = ConflictGraph(5, EDGES)
    lp = CompactConflictGraphLP(cg, len(BIDS))
    agent = lambda s: cls(VALS, BIDS, cg, T=T, budget=BUDGET, seed=s, **kwargs)
    if name.startswith("sw"):
        env = lambda s: PiecewiseStationaryAuctionEnv(VALS, BIDS, cg, BUDGET, PHASES, PHASE_LENGTHS, seed=s)
        ref = env(0)
        opt, _ = ref.per_phase_clairvoyant_series(lp, RHO)
        true_f = np.concatenate(
            [np.repeat(f[None], n, axis=0) for (f, _), n in zip(ref.phase_true_rewards_and_costs(), PHASE_LENGTHS)]
        )
        res = run_trials(env, agent, opt, true_f, n_trials=10, base_seed=700)
    else:
        env = lambda s: MultiCampaignAuctionEnv(VALS, BIDS, cg, T=T, budget=BUDGET, beta_params=BETAS, seed=s)
        true_f, true_c = env(0).true_expected_rewards_and_costs()
        opt = lp.solve(true_f, true_c, RHO)[2]
        res = run_trials(env, agent, opt, true_f, n_trials=10, base_seed=400, full_feedback=True)
    t_dep = res["depletion_round_mean"]
    return name, {
        "regret_mean": res["final_pseudo_regret_mean"],
        "regret_se": res["final_pseudo_regret_se"],
        "depletion_round_mean": t_dep,
        "spend_rate_vs_rho": res["final_cost_mean"] / t_dep / RHO,
    }


def main() -> None:
    with ProcessPoolExecutor(max_workers=min(7, os.cpu_count() or 1)) as pool:
        out = dict(pool.map(run_job, JOBS))
    (PROJECT_ROOT / "results" / "ablation_summary.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k:28s} regret {v['regret_mean']:7.1f} +- {v['regret_se']:5.1f}  t_dep {v['depletion_round_mean']:7.0f}  spend/rho {v['spend_rate_vs_rho']:.2f}")


if __name__ == "__main__":
    main()
