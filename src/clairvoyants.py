"""Exact LP clairvoyants and optimistic LP solvers for single and multi-campaign bidding."""

from __future__ import annotations

import numpy as np
from scipy import optimize, sparse

from .conflict_graph import ConflictGraph


def solve_single_campaign_lp(
    expected_f: np.ndarray,
    expected_c: np.ndarray,
    rho: float,
) -> tuple[np.ndarray, float, float]:
    """Solve max_{gamma in Delta(B)} f^T gamma s.t. c^T gamma <= rho analytically in O(K^2)."""
    f = np.asarray(expected_f, dtype=float)
    c = np.asarray(expected_c, dtype=float)
    K = len(f)

    best_val = -np.inf
    best_gamma: np.ndarray | None = None

    # Optimal vertex of a 2-constraint simplex LP has support size <= 2.
    low_indices = [k for k in range(K) if c[k] <= rho + 1e-12]
    high_indices = [k for k in range(K) if c[k] > rho + 1e-12]

    for k in low_indices:
        if f[k] > best_val:
            best_val = float(f[k])
            gamma = np.zeros(K, dtype=float)
            gamma[k] = 1.0
            best_gamma = gamma

    for i in low_indices:
        if c[i] >= rho - 1e-12:
            continue
        for j in high_indices:
            denom = c[j] - c[i]
            if denom <= 1e-12:
                continue
            alpha = (rho - c[i]) / denom
            alpha = float(np.clip(alpha, 0.0, 1.0))
            val = (1.0 - alpha) * f[i] + alpha * f[j]
            if val > best_val:
                best_val = float(val)
                gamma = np.zeros(K, dtype=float)
                gamma[i] = 1.0 - alpha
                gamma[j] = alpha
                best_gamma = gamma

    if best_gamma is None:
        raise RuntimeError("Single-campaign LP is infeasible (all costs exceed rho).")

    return best_gamma, float(f @ best_gamma), float(c @ best_gamma)


class CompactConflictGraphLP:
    """Compact exact LP over maximal independent sets M in I_max(G).

    Variables:
        - y_m >= 0 for each m in {0, ..., M-1}, with sum_m y_m = 1
        - z_{m, i, k} >= 0 for each m, each i in M_m, and each bid k in {0, ..., K-1},
          satisfying sum_k z_{m, i, k} = y_m.
    """

    def __init__(self, conflict_graph: ConflictGraph, n_bids: int) -> None:
        self.conflict_graph = conflict_graph
        self.N = conflict_graph.n_campaigns
        self.K = int(n_bids)
        self.maximal_sets = conflict_graph.maximal_independent_sets()
        self.num_m = len(self.maximal_sets)

        # Variable layout: [y_0 .. y_{M-1}, z_{m, i, k} ...]
        self._z_slices: list[list[tuple[int, int, int]]] = []
        col = self.num_m
        for m_idx, m_set in enumerate(self.maximal_sets):
            per_campaign: list[tuple[int, int, int]] = []
            for camp in m_set:
                per_campaign.append((camp, col, col + self.K))
                col += self.K
            self._z_slices.append(per_campaign)
        self.n_vars = col

        # Prebuild sparse equality matrix A_eq:
        #   Row 0: sum_m y_m = 1
        #   Remaining rows: for each (m, i in M_m), sum_k z_{m,i,k} - y_m = 0
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for m_idx in range(self.num_m):
            rows.append(0)
            cols.append(m_idx)
            data.append(1.0)

        eq_row = 1
        for m_idx, per_campaign in enumerate(self._z_slices):
            for _camp, start, end in per_campaign:
                rows.append(eq_row)
                cols.append(m_idx)
                data.append(-1.0)
                for c_idx in range(start, end):
                    rows.append(eq_row)
                    cols.append(c_idx)
                    data.append(1.0)
                eq_row += 1

        self.n_eq = eq_row
        self._A_eq = sparse.csc_matrix((data, (rows, cols)), shape=(self.n_eq, self.n_vars))
        self._b_eq = np.zeros(self.n_eq, dtype=float)
        self._b_eq[0] = 1.0

    def solve(
        self,
        f_matrix: np.ndarray,
        c_matrix: np.ndarray,
        rho: float,
    ) -> tuple[np.ndarray, list[np.ndarray], float, float]:
        """Solve the compact LP for (N, K) utility matrix ``f_matrix`` and cost matrix ``c_matrix``."""
        f = np.asarray(f_matrix, dtype=float)
        c = np.asarray(c_matrix, dtype=float)
        if f.shape != (self.N, self.K) or c.shape != (self.N, self.K):
            raise ValueError(f"Expected matrices of shape {(self.N, self.K)}.")

        c_obj = np.zeros(self.n_vars, dtype=float)
        cost_row = np.zeros(self.n_vars, dtype=float)

        for per_campaign in self._z_slices:
            for camp, start, end in per_campaign:
                c_obj[start:end] = -f[camp]
                cost_row[start:end] = c[camp]

        res = optimize.linprog(
            c=c_obj,
            A_ub=cost_row[None, :],
            b_ub=np.array([rho], dtype=float),
            A_eq=self._A_eq,
            b_eq=self._b_eq,
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"Compact conflict-graph LP failed: {res.message}")

        x = np.clip(res.x, 0.0, None)
        y_probs = x[: self.num_m].copy()
        y_sum = float(np.sum(y_probs))
        if y_sum <= 0.0:
            y_probs = np.zeros(self.num_m, dtype=float)
            y_probs[0] = 1.0
        else:
            y_probs /= y_sum

        z_per_m: list[np.ndarray] = []
        for per_campaign in self._z_slices:
            z_m = np.zeros((len(per_campaign), self.K), dtype=float)
            for local_idx, (_camp, start, end) in enumerate(per_campaign):
                z_m[local_idx] = x[start:end]
            z_per_m.append(z_m)

        opt_utility = float(-c_obj @ x)
        opt_cost = float(cost_row @ x)
        return y_probs, z_per_m, opt_utility, opt_cost

    def sample_action(
        self,
        y_probs: np.ndarray,
        z_per_m: list[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample a valid bid-index vector of length N from the LP solution."""
        m_idx = int(rng.choice(self.num_m, p=y_probs))
        m_set = self.maximal_sets[m_idx]
        y_m = float(y_probs[m_idx])
        z_m = z_per_m[m_idx]

        bid_indices = np.zeros(self.N, dtype=int)
        for local_idx, camp in enumerate(m_set):
            if y_m <= 1e-12:
                bid_indices[camp] = 0
                continue
            probs = np.clip(z_m[local_idx], 0.0, None)
            s = float(np.sum(probs))
            if s <= 1e-12:
                bid_indices[camp] = 0
            else:
                probs = probs / s
                bid_indices[camp] = int(rng.choice(self.K, p=probs))
        return bid_indices


def solve_multi_campaign_bruteforce_lp(
    f_matrix: np.ndarray,
    c_matrix: np.ndarray,
    conflict_graph: ConflictGraph,
    rho: float,
) -> tuple[float, float]:
    """Reference brute-force LP over all valid superarms (for small-graph unit testing)."""
    f = np.asarray(f_matrix, dtype=float)
    c = np.asarray(c_matrix, dtype=float)
    N, K = f.shape

    superarms: list[np.ndarray] = []
    for indep in conflict_graph.all_independent_sets():
        if len(indep) == 0:
            superarms.append(np.zeros(N, dtype=int))
            continue
        grids = np.meshgrid(*([np.arange(1, K)] * len(indep)), indexing="ij")
        combos = np.stack([g.ravel() for g in grids], axis=1)
        for combo in combos:
            vec = np.zeros(N, dtype=int)
            vec[list(indep)] = combo
            superarms.append(vec)

    arm_f = np.array([sum(f[i, vec[i]] for i in range(N)) for vec in superarms], dtype=float)
    arm_c = np.array([sum(c[i, vec[i]] for i in range(N)) for vec in superarms], dtype=float)

    n_arms = len(superarms)
    res = optimize.linprog(
        c=-arm_f,
        A_ub=arm_c[None, :],
        b_ub=np.array([rho], dtype=float),
        A_eq=np.ones((1, n_arms), dtype=float),
        b_eq=np.array([1.0], dtype=float),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Bruteforce LP failed: {res.message}")

    x = np.clip(res.x, 0.0, None)
    x /= np.sum(x)
    return float(arm_f @ x), float(arm_c @ x)


def solve_joint_piecewise_lp(
    phase_fc_list: list[tuple[np.ndarray, np.ndarray]],
    phase_lengths: list[int],
    conflict_graph: ConflictGraph,
    budget: float,
) -> dict:
    """Solve exact global dynamic clairvoyant LP across P phases sharing one budget B."""
    if len(phase_fc_list) != len(phase_lengths):
        raise ValueError("phase_fc_list and phase_lengths must match in length.")
    if not phase_fc_list:
        raise ValueError("At least one phase is required.")

    N, K = phase_fc_list[0][0].shape
    base_lp = CompactConflictGraphLP(conflict_graph, K)
    P = len(phase_fc_list)
    T_total = sum(int(L) for L in phase_lengths)

    n_block = base_lp.n_vars
    total_vars = P * n_block

    c_obj = np.zeros(total_vars, dtype=float)
    cost_row = np.zeros(total_vars, dtype=float)
    eq_blocks = [base_lp._A_eq for _ in range(P)]
    A_eq = sparse.block_diag(eq_blocks, format="csc")
    b_eq = np.concatenate([base_lp._b_eq for _ in range(P)])

    for p, ((f_p, c_p), L_p) in enumerate(zip(phase_fc_list, phase_lengths)):
        offset = p * n_block
        for per_campaign in base_lp._z_slices:
            for camp, start, end in per_campaign:
                c_obj[offset + start : offset + end] = -float(L_p) * f_p[camp]
                cost_row[offset + start : offset + end] = float(L_p) * c_p[camp]

    res = optimize.linprog(
        c=c_obj,
        A_ub=cost_row[None, :],
        b_ub=np.array([float(budget)], dtype=float),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Joint piecewise LP failed: {res.message}")

    x = np.clip(res.x, 0.0, None)
    phase_utilities: list[float] = []
    phase_costs: list[float] = []
    for p, L_p in enumerate(phase_lengths):
        offset = p * n_block
        sl = slice(offset, offset + n_block)
        u_p = float(-c_obj[sl] @ x[sl]) / max(float(L_p), 1.0)
        c_p = float(cost_row[sl] @ x[sl]) / max(float(L_p), 1.0)
        phase_utilities.append(u_p)
        phase_costs.append(c_p)

    total_utility = float(-c_obj @ x)
    return {
        "total_utility": total_utility,
        "mean_per_round_utility": total_utility / max(T_total, 1),
        "phase_utilities": phase_utilities,
        "phase_costs": phase_costs,
    }
