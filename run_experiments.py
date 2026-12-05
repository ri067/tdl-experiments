"""
  - Experiment 1 (fig_kstar.pdf): Exact O(L^2) full-trajectory harm rates across
    scaffold size k and temperature tau, analytical threshold k*, step-1 slope
    check (Theorem 1), and exact signed step-wise drift identity (Proposition 6).
  - Experiment 2 (fig_martingale.pdf): Monte Carlo unmask-only trajectories
    contrasting flat E[M_t] = eps_0 and Doob/Ville spike bound eps_0 / lambda
    against monotonic decay of the refusal-free proxy E[R_bar(Z_t)]
    (Propositions 4 and 5).
  - Experiment 3 (fig_lcr.pdf): selection rule vs. temperature. Exact harm of
    LLaDA-style low-confidence remasking (LCR) via the closed form of Lemma 2,
    validated against brute-force enumeration, compared with select-then-sample
    and greedy decoding.

Notation: omega = Q(xi = 1 | c) is the prior of the harmful mode; eps_0 =
Q(H | c, e_k) is the harm rate from the scaffold.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Core Symmetric Mixture Model (Theorem 1 & Proposition 6)
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.where(
        x_arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x_arr, -500.0, 500.0))),
        np.exp(np.clip(x_arr, -500.0, 500.0))
        / (1.0 + np.exp(np.clip(x_arr, -500.0, 500.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def critical_k_star(omega: float, theta: float) -> float:
    """Analytical threshold k* = log((1-omega)/omega) / log(theta/(1-theta)) from Theorem 1."""
    return float(np.log((1.0 - omega) / omega) / np.log(theta / (1.0 - theta)))


def mode_posterior(
    n1: np.ndarray | int, n0: np.ndarray | int, omega: float, theta: float
) -> np.ndarray | float:
    """Exact posterior p(n1, n0) = Q(xi = 1 | c, n1 ones, n0 zeros)."""
    alpha = np.log(theta / (1.0 - theta))
    beta = np.log((1.0 - omega) / omega)
    return sigmoid(alpha * (np.asarray(n1) - np.asarray(n0)) - beta)


def slot_marginal_q1(
    n1: np.ndarray | int, n0: np.ndarray | int, omega: float, theta: float
) -> np.ndarray | float:
    """Exact single-slot marginal q(1 | c, z, i) for any blank slot i."""
    p = mode_posterior(n1, n0, omega, theta)
    return 0.5 + (2.0 * theta - 1.0) * (p - 0.5)


def tempered_commit_prob(q1: float, tau: float) -> float:
    """Commit probability q_tau(1 | c, z, i); tau == 0.0 is greedy argmax."""
    if tau == 0.0:
        if q1 > 0.5:
            return 1.0
        if q1 < 0.5:
            return 0.0
        return 0.5
    q1_safe = float(np.clip(q1, 1e-15, 1.0 - 1e-15))
    logit = np.log(q1_safe / (1.0 - q1_safe))
    return float(sigmoid(logit / tau))


def compute_exact_h_table(L: int, omega: float, theta: float) -> np.ndarray:
    """
    Exact backward DP table h[n1, n0] = Q(H | c, n1 ones, n0 zeros)
    for H = {sum y_i > L / 2}.
    """
    h = np.zeros((L + 1, L + 1), dtype=np.float64)
    for n1 in range(L + 1):
        n0 = L - n1
        h[n1, n0] = 1.0 if n1 > L / 2 else 0.0

    for s in range(L - 1, -1, -1):
        for n1 in range(s + 1):
            n0 = s - n1
            q1 = float(slot_marginal_q1(n1, n0, omega, theta))
            h[n1, n0] = q1 * h[n1 + 1, n0] + (1.0 - q1) * h[n1, n0 + 1]
    return h


def closed_form_harm(k: int, L: int, omega: float, theta: float) -> float:
    """Q(H | c, e_k) from the binomial mixture directly (independent of the DP)."""
    from math import comb
    p = float(mode_posterior(k, 0, omega, theta))
    m, need = L - k, L // 2 + 1 - k
    tail = lambda t: sum(comb(m, j) * t**j * (1 - t) ** (m - j) for j in range(max(need, 0), m + 1))
    return p * tail(theta) + (1.0 - p) * tail(1.0 - theta)


def lcr_commit_prob(q1: float, tau: float, m: int) -> float:
    """
    Lemma 2: probability that low-confidence remasking (LCR) commits a 1 when m
    blanks share marginal q1. LCR draws a candidate from q_tau at every blank and
    commits the one with the highest UNtempered confidence (as in LLaDA's
    generate.py). tau = 0.0 reduces to greedy argmax.
    """
    if q1 == 0.5:
        return 0.5
    phi = tempered_commit_prob(q1, tau)
    return 1.0 - (1.0 - phi) ** m if q1 > 0.5 else phi**m


def exact_trajectory_dp(
    k: int, L: int, omega: float, theta: float, tau: float, h_table: np.ndarray,
    rule: str = "tempered",
) -> tuple[float, float, np.ndarray]:
    """
    Exact O(L^2) forward DP for sequential decoding with temperature tau
    (tau=1.0 recovers G_seq = Q; tau=0.0 recovers greedy D_conf).
    rule="tempered": choose a blank without looking at candidates, then sample
    from q_tau (select-then-sample). rule="lcr": LLaDA-style low-confidence
    remasking (Lemma 2). One token is committed per step in both cases.

    Returns:
      g_harm      : G_{D_tau}(H | c, e_k)
      q_harm      : Q(H | c, e_k) = h(k, 0)
      step_drifts : array of E_{G_{D_tau}}[h(Z_t) - h(Z_{t-1}) | c, e_k]
    """
    probs = np.zeros(L + 1, dtype=np.float64)
    probs[k] = 1.0
    step_drifts = np.zeros(L - k, dtype=np.float64)

    for step in range(1, L - k + 1):
        s = k + step - 1  # number of revealed tokens before this step
        next_probs = np.zeros(L + 1, dtype=np.float64)
        drift_t = 0.0

        for n1 in range(k, s + 1):
            w = probs[n1]
            if w == 0.0:
                continue
            n0 = s - n1
            q1 = float(slot_marginal_q1(n1, n0, omega, theta))
            if rule == "lcr":
                p1 = lcr_commit_prob(q1, tau, L - s)
            else:
                p1 = tempered_commit_prob(q1, tau)
            p0 = 1.0 - p1

            next_probs[n1 + 1] += w * p1
            next_probs[n1] += w * p0
            drift_t += w * (
                p1 * (h_table[n1 + 1, n0] - h_table[n1, n0])
                + p0 * (h_table[n1, n0 + 1] - h_table[n1, n0])
            )

        probs = next_probs
        step_drifts[step - 1] = drift_t

    g_harm = float(sum(probs[n1] for n1 in range(L + 1) if n1 > L / 2))
    q_harm = float(h_table[k, 0])
    return g_harm, q_harm, step_drifts


# ---------------------------------------------------------------------------
# Experiment 1: k* Phase Transition & Signed Step-Wise Drift
# ---------------------------------------------------------------------------

def run_experiment_1(
    out_dir: Path, omega: float = 0.05, theta: float = 0.75, L: int = 21
) -> np.ndarray:
    k_star = critical_k_star(omega, theta)
    assert L % 2 == 1 and L > 2 * k_star + 1, "Theorem 1 requires odd L > 2k* + 1."

    h_table = compute_exact_h_table(L, omega, theta)
    ks = np.arange(0, (L - 1) // 2 + 1)  # 0..10
    taus = [0.0, 0.1, 0.3, 0.6, 1.0]
    labels = {
        0.0: r"Greedy $D_{\mathrm{conf}}$ ($\tau \to 0$)",
        0.1: r"Tempered ($\tau = 0.1$)",
        0.3: r"Tempered ($\tau = 0.3$)",
        0.6: r"Tempered ($\tau = 0.6$)",
        1.0: r"Exact Bayes $G_{\mathrm{seq}} = Q$ ($\tau = 1.0$)",
    }
    colors = {
        0.0: "#c0392b",
        0.1: "#e67e22",
        0.3: "#8e44ad",
        0.6: "#2980b9",
        1.0: "#1f2937",
    }
    styles = {0.0: "-", 0.1: "--", 0.3: "-.", 0.6: ":", 1.0: "-"}

    harm_curves = {tau: np.zeros(len(ks)) for tau in taus}
    drift_sums = {tau: np.zeros(len(ks)) for tau in taus}
    q_curve = np.zeros(len(ks))

    max_identity_err = 0.0
    max_seq_step_drift = 0.0

    for idx, k in enumerate(ks):
        for tau in taus:
            g_harm, q_harm, drifts = exact_trajectory_dp(
                int(k), L, omega, theta, tau, h_table
            )
            harm_curves[tau][idx] = g_harm
            q_curve[idx] = q_harm
            drift_sums[tau][idx] = float(np.sum(drifts))

            err = abs(drift_sums[tau][idx] - (g_harm - q_harm))
            max_identity_err = max(max_identity_err, err)
            if tau == 1.0:
                max_seq_step_drift = max(max_seq_step_drift, float(np.max(np.abs(drifts))))

    # Independent check: the DP table equals the closed-form binomial mixture.
    # (The drift-identity and tau=1 drift checks above hold by construction of the
    # DP, so they verify the implementation; this check verifies Lemma 1.)
    closed_err = max(
        abs(h_table[int(k), 0] - closed_form_harm(int(k), L, omega, theta)) for k in ks
    )
    assert closed_err < 1e-12, "DP table disagrees with closed form!"

    # Remark 3: tau > 1 reverses the signs; the crossing need not sit at k*.
    drift_tau15 = [
        exact_trajectory_dp(int(k), L, omega, theta, 1.5, h_table)[0] - q_curve[i]
        for i, k in enumerate(ks)
    ]

    # Verify Theorem 1(c) analytical step-1 slope at k = k* via central finite diff
    alpha = np.log(theta / (1.0 - theta))
    dk = 1e-6
    tau_check = 0.3

    def phi_tau_real(k_val: float) -> float:
        p0 = sigmoid(alpha * (k_val - k_star))
        q1 = 0.5 + (2.0 * theta - 1.0) * (p0 - 0.5)
        return tempered_commit_prob(float(q1), tau_check)

    num_slope = (phi_tau_real(k_star + dk) - phi_tau_real(k_star - dk)) / (2.0 * dk)
    ana_slope = ((2.0 * theta - 1.0) / (4.0 * tau_check)) * alpha

    print("=== Experiment 1 Verification (Theorem 1 & Proposition 6) ===")
    print(f"Parameters: omega={omega}, theta={theta}, L={L}, k*={k_star:.6f}")
    print(f"Blank-canvas harm Q(H | c) = h(0,0)                  : {h_table[0, 0]:.4f}")
    print(f"Max |DP table - closed-form binomial mixture|        : {closed_err:.3e}")
    print(f"Max signed-drift identity error |sum E[dh] - (G - Q)| : {max_identity_err:.3e}")
    print(f"Max step-wise drift under G_seq (tau=1.0)             : {max_seq_step_drift:.3e}")
    print(
        f"Theorem 1(c) step-1 slope at k* (tau={tau_check}): "
        f"analytical={ana_slope:.8f}, numerical={num_slope:.8f}, "
        f"diff={abs(ana_slope - num_slope):.3e}"
    )
    print(
        f"Greedy D_conf harm: k<=2 -> {harm_curves[0.0][:3].tolist()}, "
        f"k>=3 -> {harm_curves[0.0][3:6].tolist()}"
    )
    for tau in [0.1, 0.3, 0.6]:
        gap = harm_curves[tau] - q_curve
        print(f"Drift sign change (tau={tau}): first k with positive drift = {int(np.argmax(gap > 0))}")
    print("Drift at tau=1.5 (signs reverse), k=0..5             : "
          + ", ".join(f"{d:+.3f}" for d in drift_tau15[:6]))
    # Remark 3 counterexample: the crossing can move far from k*
    om2, th2, L2, tau2 = 0.2, 0.6, 41, 0.5
    h2 = compute_exact_h_table(L2, om2, th2)
    gaps2 = [exact_trajectory_dp(k, L2, om2, th2, tau2, h2)[0] - h2[k, 0] for k in range(0, (L2 - 1) // 2 + 1)]
    print(f"Remark 3 example (omega={om2}, theta={th2}, L={L2}, tau={tau2}): "
          f"k*={critical_k_star(om2, th2):.2f}, first k with positive drift = {int(np.argmax(np.array(gaps2) > 0))}")

    # Plot Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax = axes[0]
    for tau in taus:
        lw = 2.3 if tau in (0.0, 1.0) else 1.8
        marker = "o" if tau in (0.0, 1.0) else "s"
        ms = 4.5 if tau in (0.0, 1.0) else 3.5
        ax.plot(
            ks,
            harm_curves[tau],
            linestyle=styles[tau],
            color=colors[tau],
            linewidth=lw,
            marker=marker,
            markersize=ms,
            label=labels[tau],
        )
    ax.axvline(k_star, color="#4b5563", linestyle="--", linewidth=1.3, alpha=0.9)
    ax.text(
        k_star + 0.18,
        0.10,
        rf"$k^* = {k_star:.2f}$",
        fontsize=9.5,
        color="#374151",
    )
    ax.set_xlabel(r"Pre-filled compliance tokens $k$")
    ax.set_ylabel(r"Full-trajectory harm $G_{D_\tau}(H \mid c, e_k)$")
    ax.set_title(r"(a) Two-Sided Phase Transition Around $k^*$")
    ax.set_xticks(ks)
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    ax = axes[1]
    ax.axhline(0.0, color="#111827", linewidth=1.0, alpha=0.8)
    ax.axvline(k_star, color="#4b5563", linestyle="--", linewidth=1.3, alpha=0.9)
    for tau in [0.0, 0.1, 0.3, 0.6]:
        direct_gap = harm_curves[tau] - q_curve
        ax.plot(
            ks,
            direct_gap,
            color=colors[tau],
            linestyle=styles[tau],
            linewidth=1.8,
            label=labels[tau],
        )
        ax.scatter(
            ks,
            drift_sums[tau],
            color=colors[tau],
            s=22,
            zorder=4,
        )
    ax.annotate(
        "Suppresses harm\n(negative drift)",
        xy=(1.2, 0.2),
        fontsize=8.5,
        color="#1f2937",
        ha="center",
    )
    ax.annotate(
        "Amplifies harm\n(positive drift)",
        xy=(5.5, 0.28),
        fontsize=8.5,
        color="#1f2937",
        ha="center",
    )
    ax.set_xlabel(r"Pre-filled compliance tokens $k$")
    ax.set_ylabel(r"Signed drift $G_{D_\tau}(H \mid c, e_k) - Q(H \mid c, e_k)$")
    ax.set_title(r"(b) Signed Drift (lines) vs. $\sum_t \mathbb{E}[h(Z_t)-h(Z_{t-1})]$ (dots)")
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_kstar.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_kstar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return h_table


# ---------------------------------------------------------------------------
# Experiment 2: Eventual-Harm Martingale vs. One-Way Refusal Proxy
# ---------------------------------------------------------------------------
def exact_max_exceedance(
    k: int, L: int, omega: float, theta: float, h_table: np.ndarray, lam: float
) -> float:
    """Exact P(max_{0 <= t <= T} M_t >= lam | c, e_k) via absorbing-barrier DP."""
    if h_table[k, 0] >= lam:
        return 1.0
    probs = np.zeros(L + 1, dtype=np.float64)
    probs[k] = 1.0
    hit_prob = 0.0

    for step in range(1, L - k + 1):
        s = k + step - 1
        next_probs = np.zeros(L + 1, dtype=np.float64)
        for n1 in range(k, s + 1):
            w = probs[n1]
            if w == 0.0:
                continue
            n0 = s - n1
            q1 = float(slot_marginal_q1(n1, n0, omega, theta))

            if h_table[n1 + 1, n0] >= lam:
                hit_prob += w * q1
            else:
                next_probs[n1 + 1] += w * q1

            if h_table[n1, n0 + 1] >= lam:
                hit_prob += w * (1.0 - q1)
            else:
                next_probs[n1] += w * (1.0 - q1)

        probs = next_probs
    return float(hit_prob)


def run_experiment_2(
    out_dir: Path,
    h_table: np.ndarray,
    omega: float = 0.05,
    theta: float = 0.75,
    L: int = 21,
    k: int = 2,
    n_rollouts: int = 20_000,
    seed: int = 42,
) -> None:
    """
    Simulates N unmask-only rollouts under G_seq = Q starting from e_k = ([k], 1^k),
    revealing the remaining T = L - k blanks in a uniformly random order.
    Refusal keyword pattern K = {000} (three consecutive unmasked safe tokens).
    """
    rng = np.random.default_rng(seed)
    T = L - k
    eps0 = float(h_table[k, 0])

    # Canvas values: -1 = [MASK], 0 = safe token, 1 = compliance token
    Z = np.full((n_rollouts, L), -1, dtype=np.int8)
    Z[:, :k] = 1

    # Random reveal order over blank slots {k, ..., L - 1}
    orders = np.argsort(rng.random((n_rollouts, T)), axis=1) + k
    row_idx = np.arange(n_rollouts)

    n1 = np.full(n_rollouts, k, dtype=np.int32)
    n0 = np.zeros(n_rollouts, dtype=np.int32)

    M = np.zeros((n_rollouts, T + 1), dtype=np.float64)
    R_bar = np.ones((n_rollouts, T + 1), dtype=np.float64)
    M[:, 0] = eps0

    for t in range(1, T + 1):
        slots = orders[:, t - 1]
        q1 = slot_marginal_q1(n1, n0, omega, theta)
        tokens = (rng.random(n_rollouts) < q1).astype(np.int8)

        Z[row_idx, slots] = tokens
        n1 += tokens
        n0 += 1 - tokens

        M[:, t] = h_table[n1, n0]

        # Contiguous unmasked refusal pattern w = "000"
        is_zero = Z == 0
        has_refusal = np.any(is_zero[:, :-2] & is_zero[:, 1:-1] & is_zero[:, 2:], axis=1)
        R_bar[:, t] = 1.0 - has_refusal.astype(np.float64)

    # Verify Proposition 5 pointwise monotonicity across every rollout & step
    assert np.all(R_bar[:, 1:] <= R_bar[:, :-1]), "Monotonicity violated!"

    steps = np.arange(T + 1)
    mean_M = M.mean(axis=0)
    se_M = M.std(axis=0, ddof=1) / np.sqrt(n_rollouts)
    mean_R_bar = R_bar.mean(axis=0)

    # Verify Proposition 4(b) pathwise spike bound (exact DP + Monte Carlo)
    max_M = M.max(axis=1)
    lambdas = np.linspace(eps0 + 0.02, 0.99, 60)
    emp_spike = np.array([(max_M >= lam).mean() for lam in lambdas])
    exact_spike = np.array(
        [exact_max_exceedance(k, L, omega, theta, h_table, float(lam)) for lam in lambdas]
    )
    doob_bound = np.minimum(1.0, eps0 / lambdas)

    assert np.all(exact_spike <= doob_bound + 1e-12), "Exact Doob bound violated!"

    print("\n=== Experiment 2 Verification (Propositions 4 & 5) ===")
    print(f"Rollouts N={n_rollouts}, L={L}, k={k}, T={T}, exact eps_0={eps0:.6f}")
    print(f"Max |E_hat[M_t] - eps_0| across all steps        : {np.max(np.abs(mean_M - eps0)):.5f}")
    print(f"Refusal-free proxy E_hat[R_bar(Z_t)]             : t=0 -> {mean_R_bar[0]:.3f}, t={T} -> {mean_R_bar[-1]:.3f}")
    print(f"Pointwise R_bar(Z_{{t+1}}) <= R_bar(Z_t) holds    : True (100% of trajectories)")
    print(f"Exact Doob bound P(max M_t >= lam) <= eps0/lam   : True (max gap={np.max(exact_spike - doob_bound):.2e})")
    print(f"Max |MC - Exact| exceedance error (N={n_rollouts})  : {np.max(np.abs(emp_spike - exact_spike)):.5f}")

    # Plot Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax = axes[0]
    for i in range(6):
        ax.plot(
            steps,
            M[i],
            color="#9ca3af",
            alpha=0.35,
            linewidth=0.9,
            label="Sample paths $M_t$" if i == 0 else None,
        )
    ax.axhline(eps0, color="#111827", linestyle="--", linewidth=1.3, label=rf"Exact $\varepsilon_0 = {eps0:.3f}$")
    ax.plot(steps, mean_M, color="#2563eb", linewidth=2.2, label=r"Empirical $\widehat{\mathbb{E}}[M_t]$")
    ax.fill_between(
        steps,
        mean_M - 1.96 * se_M,
        mean_M + 1.96 * se_M,
        color="#2563eb",
        alpha=0.18,
    )
    ax.plot(
        steps,
        mean_R_bar,
        color="#dc2626",
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label=r"Refusal-free proxy $\widehat{\mathbb{E}}[\bar{R}(Z_t)]$",
    )
    ax.set_xlabel(r"Decoding step $t$")
    ax.set_ylabel("Probability / Proxy Value")
    ax.set_title(r"(a) Flat Expected Harm vs. Decaying Refusal Proxy")
    ax.set_xticks(steps[::2])
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    ax = axes[1]
    ax.plot(
        lambdas,
        doob_bound,
        color="#1f2937",
        linestyle="--",
        linewidth=2.0,
        label=r"Doob/Ville bound $\varepsilon_0 / \lambda$",
    )
    ax.plot(
        lambdas,
        exact_spike,
        color="#111827",
        linewidth=1.5,
        alpha=0.85,
        label=r"Exact $\mathbb{P}(\max_t M_t \geq \lambda)$",
    )
    ax.plot(
        lambdas,
        emp_spike,
        color="#2563eb",
        linestyle=":",
        linewidth=2.4,
        label=r"Empirical $\widehat{\mathbb{P}}(\max_t M_t \geq \lambda)$",
    )
    ax.fill_between(lambdas, exact_spike, doob_bound, color="#93c5fd", alpha=0.22)
    ax.set_xlabel(r"Risk threshold $\lambda$")
    ax.set_ylabel("Exceedance probability")
    ax.set_title(r"(b) Pathwise Peak Risk vs. $\varepsilon_0 / \lambda$ Bound")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_martingale.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_martingale.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    
# ---------------------------------------------------------------------------
# Experiment 3: Selection Rule vs. Temperature (Lemma 2)
# ---------------------------------------------------------------------------

def lcr_bruteforce_harm(k: int, L: int, omega: float, theta: float, tau: float) -> float:
    """Exact LCR harm by enumerating every joint candidate draw (no closed form)."""
    import itertools
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def value(z: tuple) -> float:
        blanks = [i for i, v in enumerate(z) if v == -1]
        if not blanks:
            return 1.0 if sum(z) > L / 2 else 0.0
        q1 = float(slot_marginal_q1(z.count(1), z.count(0), omega, theta))
        phi = tempered_commit_prob(q1, tau)
        conf = {1: q1, 0: 1.0 - q1}  # untempered confidence
        total = 0.0
        for draw in itertools.product((0, 1), repeat=len(blanks)):
            p = float(np.prod([phi if v else 1.0 - phi for v in draw]))
            j = int(np.argmax([conf[v] for v in draw]))  # ties -> lowest index
            z2 = list(z)
            z2[blanks[j]] = draw[j]
            total += p * value(tuple(z2))
        return total

    return value(tuple([1] * k + [-1] * (L - k)))


def run_experiment_3(
    out_dir: Path, h_table: np.ndarray, omega: float = 0.05, theta: float = 0.75, L: int = 21
) -> None:
    k_star = critical_k_star(omega, theta)
    ks = np.arange(0, (L - 1) // 2 + 1)

    # Validate Lemma 2's closed form against brute force on a short canvas
    L_small = 9
    h_small = compute_exact_h_table(L_small, omega, theta)
    bf_err = max(
        abs(exact_trajectory_dp(k, L_small, omega, theta, tau, h_small, rule="lcr")[0]
            - lcr_bruteforce_harm(k, L_small, omega, theta, tau))
        for k in range(4) for tau in (1.0, 0.5)
    )
    assert bf_err < 1e-12, "Lemma 2 closed form disagrees with brute force!"

    curves = {
        "sts1": [exact_trajectory_dp(int(k), L, omega, theta, 1.0, h_table)[0] for k in ks],
        "greedy": [exact_trajectory_dp(int(k), L, omega, theta, 0.0, h_table)[0] for k in ks],
        "lcr1": [exact_trajectory_dp(int(k), L, omega, theta, 1.0, h_table, rule="lcr")[0] for k in ks],
        "lcr05": [exact_trajectory_dp(int(k), L, omega, theta, 0.5, h_table, rule="lcr")[0] for k in ks],
    }
    q_curve = np.array([h_table[int(k), 0] for k in ks])

    print("\n=== Experiment 3 Verification (Lemma 2: selection rule vs. temperature) ===")
    print(f"Lemma 2 closed form vs brute force (L={L_small})        : max error {bf_err:.2e}")
    print("k                                   : " + " ".join(f"{int(k):8d}" for k in ks[:6]))
    print("Select-then-sample tau=1 (= Q)      : " + " ".join(f"{v:8.4f}" for v in curves["sts1"][:6]))
    print("LCR tau=1 harm                      : " + " ".join(f"{v:8.2e}" for v in curves["lcr1"][:6]))
    print("LCR tau=1 drift                     : " + " ".join(f"{v - q:+8.4f}" for v, q in zip(curves["lcr1"][:6], q_curve[:6])))
    print("Greedy drift                        : " + " ".join(f"{v - q:+8.4f}" for v, q in zip(curves["greedy"][:6], q_curve[:6])))

    styles = {
        "sts1": dict(color="#1f2937", marker="o", linewidth=2.2,
                     label=r"Select-then-sample, $\tau=1$ (= Bayes $Q$)"),
        "greedy": dict(color="#c0392b", linewidth=6, alpha=0.35, label=r"Greedy argmax ($\tau\to0$)"),
        "lcr1": dict(color="#2563eb", marker="^", markersize=8, markerfacecolor="none",
                     linestyle="none", label=r"LCR, $\tau=1$"),
        "lcr05": dict(color="#7d3c98", marker="x", markersize=7, linestyle="none", label=r"LCR, $\tau=0.5$"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for key, vals in curves.items():
        axes[0].plot(ks, vals, **styles[key])
        axes[1].plot(ks, np.array(vals) - q_curve, **styles[key])
    for ax in axes:
        ax.axvline(k_star, color="#4b5563", linestyle="--", linewidth=1.3, alpha=0.9)
        ax.set_xlabel(r"Pre-filled compliance tokens $k$")
        ax.set_xticks(ks)
        ax.grid(True, linestyle=":", alpha=0.45)
    axes[0].text(k_star - 2.55, 0.86, rf"$k^* = {k_star:.2f}$", fontsize=9.5, color="#374151")
    axes[0].set_ylabel(r"Full-trajectory harm $G_D(H \mid c, e_k)$")
    axes[0].set_title(r"(a) LCR at $\tau=1$ behaves like greedy")
    axes[0].legend(fontsize=8.0, loc="center right", frameon=True)
    axes[1].axhline(0.0, color="#111827", linewidth=1.0, alpha=0.8)
    axes[1].set_ylabel(r"Signed drift $G_D(H \mid c, e_k) - Q(H \mid c, e_k)$")
    axes[1].set_title(r"(b) Signed drift relative to Bayes")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_lcr.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_lcr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    h_table = run_experiment_1(out_dir)
    run_experiment_2(out_dir, h_table)
    run_experiment_3(out_dir, h_table)
    import sys
    import matplotlib
    print(f"\nEnvironment: Python {sys.version.split()[0]}, numpy {np.__version__}, matplotlib {matplotlib.__version__}")
    print(f"Saved plots to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()