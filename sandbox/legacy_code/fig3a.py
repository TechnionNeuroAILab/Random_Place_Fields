"""
Fig. 3 panel (a): rho_L(Delta theta) on a semicircular manifold.
Rows compare tanh, erf(gamma*x), ReLU, and softplus transfer functions.
Columns show anchored profiles, pure NNGP profiles, and positive decay width.

Tweak KNOBS, then:  python code/fig3a.py
"""
import math
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from numpy.polynomial.hermite import hermgauss

# ── KNOBS (match main.tex Fig. 3) ──────────────────────────────────────────
QUICK = True              # True → smaller net for fast iteration (~10s)
SIGMA_W, SIGMA_B = 3.0, 0.001  # high gain, tiny bias → strong layer-to-layer sharpening
K = 1024
WIDTH = 900 if QUICK else 6000
D_INPUT = 256 if QUICK else 512
DEPTH_MAX = 10
RELU_DEPTH_MAX = 6          # ReLU row: fewer layers (correlation collapses deeper)
RELU_LAYER_MIN = 2          # skip layer 1 in ReLU plots (uninformative / noisy)
LAYERS_PLOT = tuple(range(1, DEPTH_MAX + 1))
N_THETA, N_BINS = 80, 56
N_SEEDS = 1 if QUICK else 5
N_PAIR_TRIALS = 1          # fresh two-input populations per seed/profile
N_GH = 40
ERF_GAMMA = 1.0
ERF_GAMMAS = np.linspace(0.4, 2.5, 10)
RELU_BIAS = -0.15          # ReLU(x + bias); negative bias gates weak positives
RELU_BIASES = np.linspace(-0.5, 0.0, 11)
SOFTPLUS_BETA = 5.0
SOFTPLUS_BIAS = -0.25
ACTIVATIONS = ("tanh", "erf", "relu", "softplus")
THETA_MAX = np.pi          # semicircle; np.pi/2 = quarter-circle
ANCHOR_L = 1               # theory uses simulated rho at this layer
RNG_SEED = 0
_OUT_DIR = os.environ.get(
    "PAPER_BUILD_THEORY_DIR",
    os.path.join(os.path.dirname(__file__), "_build", "theory"),
)
OUT = os.path.join(_OUT_DIR, "fig3a_panel.pdf")
CMAP = plt.cm.jet

def depth_max_for(activation):
    return RELU_DEPTH_MAX if activation == "relu" else DEPTH_MAX

def layer_min_for(activation):
    return RELU_LAYER_MIN if activation == "relu" else 1

def layers_to_plot(activation):
    return tuple(range(layer_min_for(activation), depth_max_for(activation) + 1))

def color_for_layer(L, depth_max=None, layer_min=1):
    dmax = DEPTH_MAX if depth_max is None else depth_max
    return CMAP((L - layer_min) / max(dmax - layer_min, 1))

def positive_decay_width(delta, rho, frac=0.5):
    """
    Width of the positive-side decay: smallest Delta theta > 0 where
    rho_L(Delta theta) <= frac * rho_L(0)  (effective correlation length).
    """
    rho = np.asarray(rho, dtype=float)
    peak = float(rho[0])
    if peak <= 1e-12:
        return np.nan
    target = frac * peak
    cross = np.where((delta > 0) & (rho <= target))[0]
    if len(cross) == 0:
        return float(delta[-1])
    return float(delta[cross[0]])

def widths_vs_layer(profile_by_L, delta, frac=0.5):
    layers = sorted(profile_by_L.keys())
    w = [positive_decay_width(delta, profile_by_L[L], frac=frac) for L in layers]
    return np.array(layers, dtype=int), np.array(w, dtype=float)

# ── transfer functions + Gauss-Hermite NNGP expectations ───────────────────
def phi(x, activation, erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    if activation == "tanh":
        return np.tanh(x)
    if activation == "erf":
        return np.vectorize(math.erf)(erf_gamma * x).astype(float)
    if activation == "relu":
        return np.maximum(x + relu_bias, 0)
    if activation == "softplus":
        y = np.logaddexp(0.0, SOFTPLUS_BETA * (x + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        return y - np.mean(y)
    raise ValueError(f"unknown activation: {activation}")

def activation_label(activation, erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    if activation == "erf":
        return rf"erf($\gamma x$), $\gamma={erf_gamma:g}$"
    if activation == "relu":
        return rf"ReLU($x{relu_bias:+g}$)"
    if activation == "softplus":
        return rf"centered softplus($\beta(x{SOFTPLUS_BIAS:+g})$)"
    return "tanh"

def gh_phi2(var, activation, erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    if var <= 0: return 0.0
    x, w = hermgauss(N_GH)
    U = np.sqrt(2 * var) * x
    if activation == "softplus":
        Y = np.logaddexp(0.0, SOFTPLUS_BETA * (U + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        mu = float(np.sum(w * Y) / np.sqrt(np.pi))
        return float(np.sum(w * (Y - mu) ** 2) / np.sqrt(np.pi))
    return float(np.sum(w * phi(U, activation, erf_gamma, relu_bias) ** 2) / np.sqrt(np.pi))

def gh_phi_phi(a, b, c, activation, erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    if a <= 0 or b <= 0: return 0.0
    r = np.clip(c / np.sqrt(a * b), -1, 1)
    s = np.sqrt(max(1 - r * r, 0))
    x, w = hermgauss(N_GH)
    X = np.sqrt(2) * x
    U, V = np.sqrt(a) * X[:, None], np.sqrt(b) * (r * X[:, None] + s * X[None, :])
    if activation == "softplus":
        Yu = np.logaddexp(0.0, SOFTPLUS_BETA * (U + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        Yv = np.logaddexp(0.0, SOFTPLUS_BETA * (V + SOFTPLUS_BIAS)) / SOFTPLUS_BETA
        weight = (w[:, None] * w[None, :]) / np.pi
        mu_u = float(np.sum(weight * Yu))
        mu_v = float(np.sum(weight * Yv))
        return float(np.sum(weight * (Yu - mu_u) * (Yv - mu_v)))
    return float(
        np.sum(
            (w[:, None] * w[None, :])
            * phi(U, activation, erf_gamma, relu_bias)
            * phi(V, activation, erf_gamma, relu_bias)
            / np.pi
        )
    )

# ── manifold + sparse network (simulation) ─────────────────────────────────
def arc_manifold(d, n, rng):
    x = rng.normal(size=d); x /= np.linalg.norm(x)
    y = rng.normal(size=d); y -= x * (x @ y); y /= np.linalg.norm(y)
    theta = np.linspace(0, THETA_MAX, n, endpoint=False)
    U = np.array([np.cos(t) * x + np.sin(t) * y for t in theta])
    return theta, U

def sparse_layer(H, rng):
    n, nprev = H.shape
    P = rng.integers(0, nprev, (WIDTH, K))
    W = rng.normal(0, SIGMA_W / np.sqrt(K), (WIDTH, K))
    b = rng.normal(0, SIGMA_B, WIDTH)
    Z = np.empty((n, WIDTH))
    for j in range(WIDTH):
        Z[:, j] = (H[:, P[j]] * W[j]).sum(1) + b[j]
    return Z

def rho_vs_delta(theta, Z):
    sig = (Z @ Z.T) / Z.shape[1]
    d = np.sqrt(np.maximum(np.diag(sig), 1e-12))
    rho = sig / (d[:, None] * d[None, :] + 1e-12)
    dp, rp = [], []
    for i in range(len(theta)):
        for j in range(i + 1, len(theta)):
            dp.append(abs(theta[j] - theta[i])); rp.append(rho[i, j])
    dp.append(0.0); rp.append(1.0)
    dp, rp = np.array(dp), np.array(rp)
    edges = np.linspace(0, THETA_MAX, N_BINS + 1)
    centers, means = 0.5 * (edges[:-1] + edges[1:]), np.full(N_BINS, np.nan)
    for b in range(N_BINS):
        m = (dp >= edges[b]) & (dp < edges[b + 1])
        if m.any(): means[b] = rp[m].mean()
    ok = np.isfinite(means)
    grid = np.linspace(0, THETA_MAX, N_THETA)
    return grid, np.interp(grid, centers[ok], means[ok], left=means[ok][0], right=means[ok][-1])

def var_sequence(depth, q0, activation, erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    """Analytic NNGP preactivation variances Sigma_xx^(ell)."""
    v = [SIGMA_W ** 2 * q0 + SIGMA_B ** 2]
    for _ in range(1, depth):
        v.append(SIGMA_W ** 2 * gh_phi2(v[-1], activation, erf_gamma, relu_bias) + SIGMA_B ** 2)
    return np.array(v)

# ── anchored NNGP theory (sim rho^(1) + sim variances) ───────────────────────
def theory_rho_anchored(rho_anchor, target_L, var_seq, activation,
                        erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    """Propagate rho(Delta theta) from layer ANCHOR_L to target_L using sim variances."""
    if target_L == ANCHOR_L:
        return rho_anchor.copy()
    out = np.empty_like(rho_anchor)
    for i, r in enumerate(rho_anchor):
        sxy = r * var_seq[ANCHOR_L - 1]
        for ell in range(ANCHOR_L, target_L):
            a = var_seq[ell - 1]
            sxy = SIGMA_W ** 2 * gh_phi_phi(a, a, sxy, activation, erf_gamma, relu_bias) + SIGMA_B ** 2
            out[i] = sxy / var_seq[ell]
    return out

# ── pure NNGP theory (rho_in = cos Delta theta + analytic variances) ─────────
def theory_rho_naive(delta, target_L, q0, activation,
                     erf_gamma=ERF_GAMMA, relu_bias=RELU_BIAS):
    """Naive closure: input correlation cos(Delta theta), analytic NNGP throughout."""
    var_seq = var_sequence(target_L, q0, activation, erf_gamma, relu_bias)
    out = np.empty_like(delta)
    for i, d in enumerate(delta):
        rho = float(np.cos(d))
        sxy = rho * var_seq[0]
        for ell in range(1, target_L):
            a = var_seq[ell - 1]
            sxy = SIGMA_W ** 2 * gh_phi_phi(a, a, sxy, activation, erf_gamma, relu_bias) + SIGMA_B ** 2
            rho = sxy / var_seq[ell]
        out[i] = rho
    return out

def sweep_widths(activation, values, param_name):
    """Pure-NNGP half-width vs activation parameter, colored by layer."""
    layers = layers_to_plot(activation)
    widths = {L: [] for L in layers}
    for value in values:
        for L in layers:
            if param_name == "erf_gamma":
                rho = theory_rho_naive(delta, L, q0, activation, erf_gamma=float(value))
            elif param_name == "relu_bias":
                rho = theory_rho_naive(delta, L, q0, activation, relu_bias=float(value))
            else:
                raise ValueError(f"unknown sweep parameter: {param_name}")
            widths[L].append(positive_decay_width(delta, rho, frac=DECAY_FRAC))
    return {L: np.array(widths[L], dtype=float) for L in layers}

# ── two-input simulations matched to the scalar NNGP closures ───────────────
def make_correlated_inputs(rho0, var0, rng):
    """Gaussian population pairs with per-feature variance var0 and corr rho0."""
    rho0 = np.asarray(rho0, dtype=float)
    x = rng.normal(size=(len(rho0), WIDTH))
    eps = rng.normal(size=(len(rho0), WIDTH))
    y = rho0[:, None] * x + np.sqrt(np.maximum(1 - rho0[:, None] ** 2, 0)) * eps
    return np.sqrt(var0) * x, np.sqrt(var0) * y

def sparse_two_input_layer(Hx, Hy, rng):
    """One shared sparse random layer for many independent two-input pairs."""
    n_pairs, nprev = Hx.shape
    P = rng.integers(0, nprev, (WIDTH, K))
    W = rng.normal(0, SIGMA_W / np.sqrt(K), (WIDTH, K))
    b = rng.normal(0, SIGMA_B, WIDTH)
    Zx, Zy = np.empty((n_pairs, WIDTH)), np.empty((n_pairs, WIDTH))
    for j in range(WIDTH):
        Zx[:, j] = (Hx[:, P[j]] * W[j]).sum(1) + b[j]
        Zy[:, j] = (Hy[:, P[j]] * W[j]).sum(1) + b[j]
    return Zx, Zy

def pair_corr(Zx, Zy):
    sx = np.mean(Zx * Zx, axis=1)
    sy = np.mean(Zy * Zy, axis=1)
    sxy = np.mean(Zx * Zy, axis=1)
    return sxy / np.sqrt(np.maximum(sx * sy, 1e-12))

def simulate_two_inputs(rho0, var_seq, rng, activation, depth_max=DEPTH_MAX):
    """
    Two-input population simulation under the same scalar closure as theory.
    The first preactivation population is drawn with corr=rho0 and var=var_seq[0].
    """
    Zx, Zy = make_correlated_inputs(rho0, var_seq[0], rng)
    out = {1: pair_corr(Zx, Zy)}
    for ell in range(1, depth_max):
        Zx, Zy = sparse_two_input_layer(phi(Zx, activation), phi(Zy, activation), rng)
        out[ell + 1] = pair_corr(Zx, Zy)
    return out

def simulate_rho_profile(rho0_at_delta, var_seq, rng, activation, depth_max=DEPTH_MAX):
    """Average matched two-input simulations over seeds/trials."""
    samples = {L: [] for L in range(1, depth_max + 1)}
    for _ in range(N_SEEDS * N_PAIR_TRIALS):
        sr = np.random.default_rng(int(rng.integers(2**31)))
        out = simulate_two_inputs(rho0_at_delta, var_seq, sr, activation, depth_max=depth_max)
        for L in samples:
            samples[L].append(out[L])
    mean = {L: np.mean(samples[L], axis=0) for L in samples}
    std = {L: np.std(samples[L], axis=0) for L in samples}
    return mean, std

# ── shared setup ─────────────────────────────────────────────────────────────
rng = np.random.default_rng(RNG_SEED)
theta, U = arc_manifold(D_INPUT, N_THETA, rng)
delta = np.linspace(0, THETA_MAX, N_THETA)
q0 = float((U * U).mean())

def compute_activation_results(activation, seed):
    """Run manifold sim, NNGP theory, and matched two-input sims for one phi."""
    local_rng = np.random.default_rng(seed)
    depth = depth_max_for(activation)

    rho_sim = {L: [] for L in range(1, depth + 1)}
    var_runs = []
    for _ in range(N_SEEDS):
        H, vars_this = U.copy(), []
        sr = np.random.default_rng(int(local_rng.integers(2**31)))
        for ell in range(depth):
            Z = sparse_layer(H, sr)
            vars_this.append((Z ** 2).mean())
            _, r = rho_vs_delta(theta, Z)
            rho_sim[ell + 1].append(r)
            H = phi(Z, activation)
        var_runs.append(vars_this)

    var_mean = np.mean(var_runs, axis=0)
    rho_sim_mean = {L: np.mean(rho_sim[L], 0) for L in rho_sim}
    rho_sim_std = {L: np.std(rho_sim[L], 0) for L in rho_sim}

    rho_anchor = rho_sim_mean[ANCHOR_L]
    rho_th_anch = {
        L: theory_rho_anchored(rho_anchor, L, var_mean[:L], activation)
        for L in range(1, depth + 1)
    }
    rho_th_naive = {
        L: theory_rho_naive(delta, L, q0, activation)
        for L in range(1, depth + 1)
    }

    rho_2inp_pure_mean, rho_2inp_pure_std = simulate_rho_profile(
        np.cos(delta), var_sequence(depth, q0, activation), local_rng, activation, depth_max=depth,
    )
    rho_2inp_anch_mean, rho_2inp_anch_std = simulate_rho_profile(
        rho_anchor, var_mean[:depth], local_rng, activation, depth_max=depth,
    )

    return {
        "rho_sim_mean": rho_sim_mean,
        "rho_sim_std": rho_sim_std,
        "rho_th_anch": rho_th_anch,
        "rho_th_naive": rho_th_naive,
        "rho_2inp_anch_mean": rho_2inp_anch_mean,
        "rho_2inp_anch_std": rho_2inp_anch_std,
        "rho_2inp_pure_mean": rho_2inp_pure_mean,
        "rho_2inp_pure_std": rho_2inp_pure_std,
        "var_mean": var_mean,
        "rho_anchor": rho_anchor,
    }

results_by_activation = {
    activation: compute_activation_results(activation, RNG_SEED + 1000 * i)
    for i, activation in enumerate(ACTIVATIONS)
}

# ── plot: activation rows x (anchored | pure | width | parameter sweep) ─────
def _ylim_from_arrays(arrays, pad_frac=0.06):
    y_lo, y_hi = min(arrays), max(arrays)
    ypad = pad_frac * (y_hi - y_lo) if y_hi > y_lo else 0.08
    return y_lo - ypad, y_hi + ypad

DECAY_FRAC = 0.5  # half-max of rho(0) on the positive decay branch

fig, axes = plt.subplots(
    len(ACTIVATIONS), 4, figsize=(18.5, 10.5), constrained_layout=True,
)

anch_handles = [
    Line2D([0], [0], color="k", lw=1.4, ls="-", label="manifold sim"),
    Line2D([0], [0], color="k", lw=1.4, ls="--", label="anchored"),
    Line2D([0], [0], color="k", lw=1.4, ls="-", label="2-inp sim"),
]
pure_handles = [
    Line2D([0], [0], color="k", lw=1.4, ls="--", label="pure NNGP"),
    Line2D([0], [0], color="k", lw=1.4, ls="-", label="2-inp sim"),
]

for row, activation in enumerate(ACTIVATIONS):
    res = results_by_activation[activation]
    ax_anch, ax_pure, ax_width, ax_sweep = axes[row]
    y_anch, y_pure = [], []
    layers_plot = layers_to_plot(activation)
    dmax = depth_max_for(activation)
    lmin = layer_min_for(activation)

    for L in layers_plot:
        c = color_for_layer(L, dmax, lmin)
        m, s = res["rho_sim_mean"][L], res["rho_sim_std"][L]
        pair_pure = res["rho_2inp_pure_mean"][L]
        pair_pure_s = res["rho_2inp_pure_std"][L]
        pair_anch = res["rho_2inp_anch_mean"][L]
        pair_anch_s = res["rho_2inp_anch_std"][L]

        y_anch.extend(m - s); y_anch.extend(m + s)
        y_anch.extend(res["rho_th_anch"][L])
        y_anch.extend(pair_anch - pair_anch_s); y_anch.extend(pair_anch + pair_anch_s)
        ax_anch.fill_between(delta, m - s, m + s, color=c, alpha=0.10, lw=0)
        ax_anch.plot(delta, m, color=c, lw=1.3, ls="-")
        ax_anch.plot(delta, res["rho_th_anch"][L], ls="--", color=c, lw=1.5)
        ax_anch.plot(delta, pair_anch, ls="-", color=c, lw=1.1, alpha=0.95)

        y_pure.extend(res["rho_th_naive"][L])
        y_pure.extend(pair_pure - pair_pure_s); y_pure.extend(pair_pure + pair_pure_s)
        ax_pure.plot(delta, res["rho_th_naive"][L], ls="--", color=c, lw=1.5)
        ax_pure.plot(delta, pair_pure, ls="-", color=c, lw=1.1, alpha=0.95)

    ax_anch.set(
        xlim=(0, THETA_MAX), ylim=_ylim_from_arrays(y_anch),
        title=f"{activation_label(activation)}: anchored-matched",
    )
    ax_pure.set(
        xlim=(0, THETA_MAX), ylim=_ylim_from_arrays(y_pure),
        title=rf"{activation_label(activation)}: pure NNGP",
    )
    ax_anch.set_ylabel(r"Preactivation correlation $\rho_L$")
    if row == len(ACTIVATIONS) - 1:
        ax_anch.set_xlabel(r"Angular separation $\Delta\theta$")
        ax_pure.set_xlabel(r"Angular separation $\Delta\theta$")
        ax_width.set_xlabel(r"Layer $L$")
        ax_sweep.set_xlabel("Transfer-function parameter")
    if row == 0:
        ax_anch.legend(handles=anch_handles, fontsize=6.2, frameon=False, loc="upper right")
        ax_pure.legend(handles=pure_handles, fontsize=6.2, frameon=False, loc="upper right")

    # Column 3: same pair as column 2 (pure NNGP theory + matched two-input sim)
    width_series = [
        ("pure NNGP", res["rho_th_naive"], "s--", "#D55E00", 1.5),
        ("2-inp sim", res["rho_2inp_pure_mean"], "o-", "#E69F00", 1.3),
    ]
    for label, profiles, fmt, color, lw in width_series:
        sub = {L: profiles[L] for L in layers_plot}
        layers, w = widths_vs_layer(sub, delta, frac=DECAY_FRAC)
        ax_width.plot(layers, w, fmt, color=color, lw=lw, ms=4, label=label)

    ax_width.set(
        xlim=(lmin - 0.5, dmax + 0.5),
        ylabel=rf"$\Delta\theta_{{1/2}}$ ($\rho \leq {DECAY_FRAC}\rho(0)$)",
        title=f"{activation_label(activation)}: positive decay width",
    )
    ax_width.set_xticks(layers_plot)
    ax_width.grid(True, alpha=0.25, lw=0.5)
    if row == 0:
        ax_width.legend(fontsize=6.0, frameon=False, loc="upper right")

    if activation == "erf":
        erf_widths = sweep_widths("erf", ERF_GAMMAS, "erf_gamma")
        for L in layers_plot:
            ax_sweep.plot(
                ERF_GAMMAS, erf_widths[L], "o-",
                color=color_for_layer(L, dmax, lmin), lw=1.3, ms=3,
            )
        ax_sweep.set(
            xlabel=r"erf steepness $\gamma$",
            ylabel=rf"$\Delta\theta_{{1/2}}$ ($\rho \leq {DECAY_FRAC}\rho(0)$)",
            title=r"erf width vs steepness",
        )
        ax_sweep.grid(True, alpha=0.25, lw=0.5)
    else:
        ax_sweep.axis("off")

fig.suptitle(
    r"Fig.~3a: transfer functions, NNGP profiles, decay width, and parameter sweeps (QUICK)",
    fontsize=12,
)
for ax in axes.ravel():
    if ax.axison:
        sns.despine(ax=ax)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {OUT}")
