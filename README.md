# Online Learning for Multi-Campaign First-Price Auctions under Budget & Conflict-Graph Constraints

**Course Project — Online Learning Applications (Politecnico di Milano)**

This repository implements, tests, and empirically evaluates online bidding algorithms for repeated first-price advertising auctions across $N$ campaigns with a shared budget $B$ ($\rho = B/T$), a discrete bid grid $\mathcal{B}$, and an undirected **conflict graph** $G=(V,E)$ prohibiting simultaneous bidding on competing products.

---

## Problem Formulation

At each round $t \in \{1, \dots, T\}$:
1. The learner chooses a bid index $k_i \in \{0, \dots, K-1\}$ for each campaign $i \in \{0, \dots, N-1\}$ ($b_0 = 0$ denotes abstaining), subject to the active set $\{i : k_i > 0\}$ forming an **independent set** in $G$.
2. Competitors draw highest bids $m_{t,i} \in [0, 1]$; campaign $i$ wins iff $k_i > 0$ and $b_{k_i} \ge m_{t,i}$.
3. Winning campaign $i$ yields net utility $(v_i - b_{k_i})$ and consumes cost $b_{k_i}$ from remaining budget $B_t$.
4. **Feedback regimes**:
   - **Semi-bandit** (Requirements 1, 2, 4): observe win indicators $\mathbb{I}[b_{k_i} \ge m_{t,i}]$ for active campaigns.
   - **Full feedback** (Requirement 3): observe $m_{t,i}$ for all campaigns $i \in [N]$.

---

## Algorithmic & Theoretical Highlights

### 1. Monotone Bernoulli Confidence Bounds (Requirements 1, 2, 4)
In first-price auctions, both expected utility $f_i(b) = (v_i - b)\,p_i(b)$ and expected cost $c_i(b) = b\,p_i(b)$ depend on a **single unknown Bernoulli win probability** $p_i(b) = \mathbb{P}(b \ge m_i)$ that is monotonically non-decreasing in $b$.
- We build anytime confidence bounds $p_i^{\text{UCB}}(b_k), p_i^{\text{LCB}}(b_k)$ with radius $\sqrt{0.5 \ln t / N_{i,k}}$ (empirically calibrated Bernoulli Hoeffding scale) and enforce monotonicity across bids:
  $$p_i^{\text{LCB}}(b_k) \leftarrow \max_{j \le k} p_i^{\text{LCB}}(b_j), \qquad p_i^{\text{UCB}}(b_k) \leftarrow \min_{j \ge k} p_i^{\text{UCB}}(b_j).$$
- This eliminates the *"free unseen high-bid"* artifact ($c^{\text{LCB}} = 0$) in sliding-window and post-reset estimators.

### 2. Exact Conflict-Graph LP & Adaptive Budget Pacing (Requirements 1 & 2)
- **Requirement 1**: Solved **analytically in $O(K^2)$** via the exact 2-constraint simplex property (optimal basic feasible solution has support size $\le 2$).
- **Requirement 2**: `CompactConflictGraphLP` optimizes over maximal independent sets $M \in \mathcal{I}_{\max}(G)$ with distribution variables $y_m \ge 0$ ($\sum_m y_m = 1$) and conditional bid marginals $z_{m,i,k} \ge 0$ ($\sum_k z_{m,i,k} = y_m$), avoiding $|\mathcal{B}|^N$ superarm enumeration and eliminating fractional triangle relaxations. *(Note: $|\mathcal{I}_{\max}(G)| \le 3^{N/3}$ in general graphs; on perfect graphs such as our triangle+pair instance, clique constraints give an alternative polynomial LP.)*
- We also evaluate **adaptive pacing** $\rho_t = B_t / (T - t)$ alongside fixed $\rho = B/T$ to counter early budget exhaustion caused by optimistic $c^{\text{LCB}}$ underestimation.

### 3. Best-of-Both-Worlds Hierarchical Primal-Dual (Requirement 3)
To avoid enumerating all superarms in full-feedback adversarial settings, `PrimalDualCombinatorialAgent` uses **Hierarchical Hedge + Dual OGD**:
- **Outer Hedge** over maximal independent sets $M \in \mathcal{I}_{\max}(G)$ ($y_t$).
- **$N$ Shared Inner Hedges** over discrete bids $\mathcal{B}$ ($q_{t,i}$), using $O(NK + |\mathcal{I}_{\max}|)$ weights instead of $K^N$.
- Because the Lagrangian payoff $r_t(i, k) = f_{t,i,k} - \lambda_t c_{t,i,k}$ is additive across campaigns and independent of $M$, regret telescopes cleanly against **any** feasible policy $(y^*, z^*)$:
  $$R_{\text{primal}}(T) \le R_{\text{outer}}(T) + \alpha(G)\, R_{\text{inner}}(T) = O\!\left(\sqrt{T \ln |\mathcal{I}_{\max}|} + \alpha(G)\sqrt{T \ln K}\right).$$
- **Dual OGD** updates $\lambda_{t+1} = \Pi_{[0, \lambda_{\max}]}\!\big(\lambda_t - \eta_D(\rho - \mathbb{E}[c_t])\big)$ with the tight domain cap $\lambda_{\max} = \min\!\big(\frac{F_{\max}}{\rho},\, \max_{i, k>0}\frac{v_i - b_k}{b_k}\big) = 5.333$.

### 4. Non-Stationary Adaptation & Three-Baseline Diagnostics (Requirement 4)
- **`SlidingWindowCombUCBAgent`**: incremental circular buffer of size $W=600$ with monotone bounds and optional adaptive $\rho_t$ pacing.
- **`CUSUMCombUCBAgent`**: $O(1)$ per-base-arm two-sided CUSUM detector ($M=50, \varepsilon=0.12, h=8.0$) paired with $\alpha=0.05$ uniform conflict-free exploration.
- **Baselines**: Evaluated against the **Per-Phase Fixed-$\rho$ Clairvoyant**, the **Exact Joint Dynamic LP Clairvoyant** (global budget reallocation across phases), and the **Best Fixed Policy $\text{OPT}^A$**.

---

## Key Empirical Results ($T = 20{,}000$, Mean $\pm$ SE)

| Req | Setting | Algorithm | Regret / Utility | Active Horizon $t_{\text{dep}}/T$ |
|---|---|---|---|---|
| **1** | Single campaign, tight ($\rho=0.15$, 15 trials) | `UCB1NoBudgetAgent` | Regret $1399.8 \pm 6.1$ | $0.563$ ($11{,}267$) |
| **1** | Single campaign, tight ($\rho=0.15$, 15 trials) | `BudgetedUCBAgent` | **Regret $297.6 \pm 7.5$** | $0.914$ ($18{,}280$) |
| **1** | Single campaign, loose ($\rho=0.35$, 15 trials) | `BudgetedUCBAgent` | Regret $38.4 \pm 2.2$ | $1.000$ ($20{,}000$) |
| **2** | $N=5$ conflict graph, tight ($\rho=0.22$, 10 trials) | `CombUCBNoBudgetAgent` | Regret $3465.2 \pm 30.2$ | $0.431$ ($8{,}627$) |
| **2** | $N=5$ conflict graph, tight ($\rho=0.22$, 10 trials) | `BudgetedCombinatorialUCBAgent` (fixed $\rho$) | Regret $1154.3 \pm 9.5$ | $0.850$ ($17{,}006$) |
| **2** | $N=5$ conflict graph, tight ($\rho=0.22$, 10 trials) | `BudgetedCombinatorialUCBAgent` (adaptive $\rho_t$) | **Regret $454.4 \pm 9.2$** | **$0.999$ ($19{,}977$)** |
| **3A** | Stochastic BoBW ($\rho=0.22$, 10 trials) | `PrimalDualCombinatorialAgent` (full fb.) | **Regret $366.4 \pm 8.0$** | **$0.997$ ($19{,}945$)** |
| **3B** | Rapidly oscillating (vs per-trial $\text{OPT}^A$) | `PrimalDual` vs `Comb-UCB` | **$345.3 \pm 5.9$** vs $1594.7 \pm 78.8$ | **$0.999$** vs $0.902$ |
| **3C** | Adversarial `late_good` ($\tilde{\rho}\text{OPT}^A = 2328$) | `PrimalDual` vs `Comb-UCB` | **Util. $13{,}300.4 \pm 23.0$** vs $5692.6 \pm 158.5$ | $0.866$ vs $0.900$ |
| **4** | Piecewise-stationary (4 $\times$ 5k, vs per-phase $\text{OPT}$) | `CUSUMCombUCBAgent` | **Regret $1679.8 \pm 71.1$** | $0.963$ ($19{,}267$) |
| **4** | Piecewise-stationary (4 $\times$ 5k, vs per-phase $\text{OPT}$) | `SWCombUCB` (paced / fixed $\rho$) | $1720.8 \pm 16.1$ / $2464.6 \pm 21.2$ | $0.994$ / $0.851$ |
| **4** | Piecewise-stationary (4 $\times$ 5k, vs per-phase $\text{OPT}$) | `Stationary` / `PrimalDual` | $3192.4 \pm 118.8$ / $4518.2 \pm 12.5$ | $1.000$ / $1.000$ |

- **Horizon Scaling ($T \in \{5\text{k}, 10\text{k}, 20\text{k}, 40\text{k}\}$, 8 trials)**: Fitted log-log slopes $\hat{\beta}$ are consistent with $\tilde{O}(\sqrt{T})$ scaling: **Req 1 $\hat{\beta}=0.56$**, **Req 2 $\hat{\beta}=0.57$**, **Req 3 Primal-Dual $\hat{\beta}=0.52$**, with $t_{\text{dep}}/T \to 1$.
- **CUSUM Diagnostics (Req 4)**: $100\%$ shift-detection rate across all 30 phase transitions, **$15.3$ rounds** mean detection delay, and $2.8$ Phase-0 false alarms per trial across 25 base arms.

### Robustness Checks (`experiments/run_robustness.py`, seeds not used above)

- **Confidence radius**: the textbook UCB1 radius $\sqrt{2 \ln t / N}$ costs $1.3$ to $2.4\times$ more regret than the calibrated $\sqrt{0.5 \ln t / N}$ (Req 1: $552$ vs $287$; Req 2 with adaptive $\rho_t$: $1087$ vs $448$), because a lower $c^{\text{LCB}}$ makes the LP overspend. The conclusions hold under both radii: budget-aware beats budget-blind, adaptive $\rho_t$ beats fixed $\rho$, and paced CUSUM beats paced SW.
- **Requirement 4 with equal feedback**: given the same full feedback as primal-dual, paced SW and CUSUM reach regret $396 \pm 6$ and $142 \pm 19$ against the per-phase optimum, versus $4505 \pm 19$ for primal-dual. Primal-dual loses because it does not forget, not because of its feedback.
- **Replication**: the headline regrets of Requirements 1 to 3 change by less than $6\%$ on the fresh seeds.

### Ablations (`experiments/run_ablations.py`)

- **Sliding window (Req 4)**: plain per-arm bounds with fixed $\rho$ give regret $3127$ and spend $1.28\times$ the target rate; monotone bounds reduce it to $2465$, and adding adaptive pacing to $1721$.
- **Primal-dual (Req 3A)**: the loose cap $F_{\max}/\rho$ with the standard Hedge step gives $1446$; the tight cap alone gives $1113$, the $4\times$ step alone $493$, and both together $366$.

---

## Repository Structure

```text
ola_project/
├── requirements.txt
├── README.md
├── src/
│   ├── conflict_graph.py               # Undirected conflict graph & MIS enumeration
│   ├── environments.py                 # Stochastic (copula), piecewise, & adversarial envs
│   ├── clairvoyants.py                 # O(K^2) single LP, Compact LP, Joint Dynamic LP
│   ├── runner.py                       # Multi-trial runner & plotting utilities
│   └── agents/
│       ├── req1_single.py              # UCB1NoBudgetAgent, BudgetedUCBAgent
│       ├── req2_comb_ucb.py            # CombUCBNoBudgetAgent, BudgetedCombinatorialUCBAgent
│       ├── req3_primal_dual.py         # PrimalDualCombinatorialAgent (Hierarchical Hedge)
│       └── req4_nonstationary.py       # SlidingWindowCombUCBAgent, CUSUMCombUCBAgent
├── experiments/
│   ├── run_req1.py
│   ├── run_req2.py
│   ├── run_req3.py
│   ├── run_req4.py
│   ├── run_scaling.py
│   ├── run_robustness.py               # Radius, equal-feedback & fresh-seed checks
│   └── run_ablations.py                # Monotone bounds, pacing, dual cap & step size
├── tests/
│   ├── test_req1_req2.py
│   └── test_req3_req4.py
└── results/
    ├── req1_summary.json ... req4_summary.json, scaling_summary.json, robustness_summary.json, ablation_summary.json
    └── figures/                        # All generated publication plots
```

---

## Reproduction

```bash
pip install -r requirements.txt

# 1. Run unit tests (12 tests)
python -m unittest discover -s tests -v

# 2. Run benchmark suites & regenerate figures
python experiments/run_req1.py
python experiments/run_req2.py
python experiments/run_req3.py
python experiments/run_req4.py
python experiments/run_scaling.py
python experiments/run_robustness.py   # parallel, ~17 min on 8 cores
python experiments/run_ablations.py    # parallel, ~3 min
```
