"""Manuscript Fig. 4: correlation propagation sets the scale of random-network fields.

All panels are drawn here at print size (no Inkscape step), in the shared
style of ``paper_style.py``.

  a  Network schematic; units coloured by layer (LAYER_CMAP, shared by a-c, e-g).
  b  tanh network: preactivation correlation vs input separation, layers 1-10.
     Solid: network simulation on the input arc. Dashed: mean-field prediction
     (NNGP kernel recursion, main-text Eq. nngp-main).
  c  Same for ReLU(x - 0.15), layers 2-6 (layer 1 is cos(dtheta) for any phi).
  d  Half-correlation width vs layer for both networks.
  e  Mean-field prediction (ReLU network): preactivations sampled from the
     layer-L Gaussian process (dashed) and their ReLU activations (filled),
     layers 4 and 8.
  f  Network simulation: preactivations / activations of units of the same
     ReLU network, layers 4 and 8.
  g  Field statistics of the activations in layers 4 and 8: network simulation
     (filled bars, as Fig. 2i-l) vs mean-field prediction (dashed outlines).

Output: $PAPER_BUILD_THEORY_DIR/fig_4.{pdf,png} (default code/_build/theory/).

    python code/fig4_theory.py           # 2 network seeds (~1-2 min)
    python code/fig4_theory.py --full    # 5 network seeds

Network: sigma_w = 3, sigma_b = 1e-3, 8000 units per layer, each unit summing
2048 randomly chosen inputs; inputs on a semicircular arc in 256 dimensions.
"""
from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402
from paper_style import plt  # noqa: E402

# ── model (identical to legacy fig3a.py / fig3_extension.py) ────────────────
SIGMA_W, SIGMA_B = 3.0, 0.001
RELU_BIAS = -0.15            # ReLU(x + bias)
D_INPUT = 256
THETA_MAX = np.pi            # semicircular input arc
N_GH = 40
FIELD_THRESHOLD_FRAC = 0.2   # fields: contiguous bins > 20% of unit max (as Fig. 2)

TANH_LAYERS = tuple(range(1, 11))
RELU_LAYERS = tuple(range(2, 7))
EXAMPLE_LAYERS = (4, 8)
N_EXAMPLES = 2               # example units per layer in e/f (Fig. 2e shows 2 traces)
RNG_SEED = 2

_OUT_DIR = os.environ.get(
    "PAPER_BUILD_THEORY_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build", "theory"),
)
OUT_STEM = os.path.join(_OUT_DIR, "fig_4")

TRACE_COLORS = ps.TRACE_COLORS                   # Fig. 2e black / orange pair
NONLIN_COLORS = {"tanh": "0.1", "relu": "0.55"}  # panel d


# ── transfer functions and Gauss-Hermite expectations ──────────────────────
def phi(x: np.ndarray, act: str) -> np.ndarray:
    if act == "tanh":
        return np.tanh(x)
    if act == "relu":
        return np.maximum(x + RELU_BIAS, 0.0)
    raise ValueError(act)


@lru_cache(maxsize=None)
def _gh():
    x, w = hermgauss(N_GH)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


@lru_cache(maxsize=None)
def _gl(n: int = 600):
    return np.polynomial.legendre.leggauss(n)


def _e_relu_relu(q: float, c: np.ndarray) -> np.ndarray:
    """E[(X+b)_+ (Y+b)_+] for (X, Y) ~ N(0, [[q, c], [c, q]]), b = RELU_BIAS.

    Uses E[(Y+b)_+ | X=x] = mu Phi(mu/s) + s phi(mu/s) (mu = r x + b,
    s^2 = q(1-r^2)) and dense Gauss-Legendre over x > -b, where the integrand
    is smooth. Plain 2-D Gauss-Hermite cannot resolve the ReLU kink to the
    ~1e-7 accuracy needed for 1 - rho at one-bin lags; its error acts like
    white noise added to the kernel and makes GP samples rough.
    """
    from scipy.special import ndtr

    b = RELU_BIAS
    sd = np.sqrt(q)
    r = np.clip(np.asarray(c, dtype=float) / q, -1.0, 1.0)[:, None]
    nodes, weights = _gl()
    lo, hi = -b, -b + 12.0 * sd
    x = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    wx = 0.5 * (hi - lo) * weights * np.exp(-0.5 * x**2 / q) / np.sqrt(2 * np.pi * q)
    mu = r * x[None, :] + b
    s = np.sqrt(np.maximum(q * (1.0 - r**2), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s > 0, mu / s, np.sign(mu) * np.inf)
        inner = np.where(
            s > 0,
            mu * ndtr(z) + s * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi),
            np.maximum(mu, 0.0),
        )
    return np.sum(wx[None, :] * (x[None, :] + b) * inner, axis=1)


def e_phiphi(q: float, c: np.ndarray, act: str) -> np.ndarray:
    """E[phi(X) phi(Y)] for (X, Y) ~ N(0, [[q, c], [c, q]]), vectorised over c."""
    c = np.atleast_1d(np.asarray(c, dtype=float))
    if act == "relu":
        return _e_relu_relu(q, c)
    xi, w = _gh()
    r = np.clip(c / q, -1.0, 1.0)[:, None, None]
    s = np.sqrt(np.maximum(1.0 - r**2, 0.0))
    u = np.sqrt(q) * xi[None, :, None]
    v = np.sqrt(q) * (r * xi[None, :, None] + s * xi[None, None, :])
    ww = (w[:, None] * w[None, :])[None]
    return np.sum(ww * phi(u, act) * phi(v, act), axis=(1, 2))


def e_phi2(q: float, act: str) -> float:
    """E[phi(X)^2], X ~ N(0, q) (same quadrature as e_phiphi so rho(0) = 1)."""
    return float(e_phiphi(q, np.array([q]), act)[0])


def var_sequence(depth: int, q0: float, act: str) -> np.ndarray:
    """Mean-field preactivation variances q_L, L = 1..depth."""
    q = [SIGMA_W**2 * q0 + SIGMA_B**2]
    for _ in range(1, depth):
        q.append(SIGMA_W**2 * e_phi2(q[-1], act) + SIGMA_B**2)
    return np.array(q)


def mean_field_rho(delta: np.ndarray, depth: int, q0: float, act: str) -> dict[int, np.ndarray]:
    """Mean-field preactivation correlation rho_L(delta) from rho_1 = cos(delta)."""
    q = var_sequence(depth, q0, act)
    c = np.cos(delta) * q[0]
    out = {1: c / q[0]}
    for L in range(2, depth + 1):
        c = SIGMA_W**2 * e_phiphi(q[L - 2], c, act) + SIGMA_B**2
        out[L] = c / q[L - 1]
    return out


# ── finite sparse network on the input arc ─────────────────────────────────
def arc_manifold(n: int, rng: np.random.Generator):
    x = rng.normal(size=D_INPUT)
    x /= np.linalg.norm(x)
    y = rng.normal(size=D_INPUT)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    theta = np.linspace(0.0, THETA_MAX, n, endpoint=False)
    return theta, np.cos(theta)[:, None] * x + np.sin(theta)[:, None] * y


def sparse_layer(h: np.ndarray, width: int, fan_in: int, rng) -> np.ndarray:
    """Each unit sums `fan_in` randomly chosen inputs with N(0, sigma_w^2/K) weights."""
    n_prev = h.shape[1]
    rows = np.repeat(np.arange(width), fan_in)
    cols = rng.integers(0, n_prev, size=width * fan_in)
    vals = rng.normal(0.0, SIGMA_W / np.sqrt(fan_in), size=width * fan_in)
    w = sp.csr_matrix((vals, (rows, cols)), shape=(width, n_prev))
    return np.asarray((w @ h.T).T) + rng.normal(0.0, SIGMA_B, size=width)


def simulate_network(u, act, depth, keep, width, fan_in, rng):
    """Preactivations z_L (positions x units) for layers in ``keep``."""
    h, out = u, {}
    for L in range(1, depth + 1):
        z = sparse_layer(h, width, fan_in, rng)
        if L in keep:
            out[L] = z
        h = phi(z, act)
    return out


def lag_correlation(z: np.ndarray) -> np.ndarray:
    """Population correlation vs lag along the arc (diagonal averages)."""
    sig = z @ z.T / z.shape[1]
    d = np.sqrt(np.diag(sig))
    rho = sig / np.outer(d, d)
    return np.array([np.mean(np.diagonal(rho, k)) for k in range(len(rho))])


def half_width(delta: np.ndarray, rho: np.ndarray, frac: float = 0.5) -> float:
    """First delta where rho falls to frac * rho(0), linearly interpolated."""
    target = frac * rho[0]
    idx = np.flatnonzero(rho <= target)
    if idx.size == 0:
        return np.nan
    i = int(idx[0])
    if i == 0:
        return 0.0
    t = (rho[i - 1] - target) / (rho[i - 1] - rho[i])
    return float(delta[i - 1] + t * (delta[i] - delta[i - 1]))


# ── field statistics (same definition as code_Rich/place_stats.py) ─────────
def field_stats(rates: np.ndarray, dtheta: float) -> dict[str, np.ndarray]:
    """rates: units x positions (non-negative)."""
    n_fields, widths, gaps = [], [], []
    for r in rates:
        peak = r.max()
        if peak <= 1e-9:
            n_fields.append(0)
            continue
        above = np.concatenate([[0], (r > FIELD_THRESHOLD_FRAC * peak).astype(int), [0]])
        edges = np.diff(above)
        start, stop = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        n_fields.append(len(start))
        widths.extend((stop - start) * dtheta)
        gaps.extend((start[1:] - stop[:-1]) * dtheta)
    return {"n_fields": np.array(n_fields, float), "widths": np.array(widths), "gaps": np.array(gaps)}


def gp_samples(rho_lag: np.ndarray, q: float, n: int, rng) -> np.ndarray:
    """Stationary GP samples on the arc grid with covariance q * rho(|i - j|)."""
    idx = np.arange(len(rho_lag))
    cov = q * rho_lag[np.abs(idx[:, None] - idx[None, :])]
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    root = evecs * np.sqrt(np.clip(evals, 0.0, None))
    return (root @ rng.normal(size=(len(rho_lag), n))).T


# ── computation ─────────────────────────────────────────────────────────────
def compute(full: bool) -> dict:
    # Width 8000 / fan-in 2048: the deep ReLU layers are close to an unstable
    # variance fixed point, so narrower nets (e.g. 2000/512) overshoot the
    # mean-field layer-8 variance ~2x and under-count fields; at this width the
    # network matches the mean-field variance and field statistics.
    width, fan_in = 8000, 2048
    n_seeds = 5 if full else 2
    n_theta = 240
    n_gp = 8000 if full else 4000

    rng = np.random.default_rng(RNG_SEED)
    theta, u = arc_manifold(n_theta, rng)
    dtheta = float(theta[1] - theta[0])
    delta = dtheta * np.arange(n_theta)
    q0 = float(np.mean(u * u))
    res = {"theta": theta, "delta": delta, "dtheta": dtheta}

    for act, layers in (("tanh", TANH_LAYERS), ("relu", RELU_LAYERS)):
        keep = set(layers) | (set(EXAMPLE_LAYERS) if act == "relu" else set())
        depth = max(keep)
        sim_rho = {L: [] for L in layers}
        pre = {L: [] for L in keep}
        for _ in range(n_seeds):
            zs = simulate_network(u, act, depth, keep, width, fan_in, rng)
            for L in keep:
                if L in sim_rho:
                    sim_rho[L].append(lag_correlation(zs[L]))
                pre[L].append(zs[L])
        q = var_sequence(depth, q0, act)
        res[act] = {
            "layers": layers,
            "q": q,
            "sim_rho": {L: np.mean(v, axis=0) for L, v in sim_rho.items()},
            "mf_rho": mean_field_rho(delta, depth, q0, act),
            "pre": {L: np.concatenate(v, axis=1).T for L, v in pre.items()},  # units x pos
        }
        for L in keep:
            emp = float(np.mean(res[act]["pre"][L] ** 2))
            print(f"  {act} L={L}: q_L mean-field={q[L - 1]:.4f}  network={emp:.4f}")

    relu = res["relu"]
    relu["gp_pre"] = {
        L: gp_samples(relu["mf_rho"][L], relu["q"][L - 1], n_gp, rng) for L in EXAMPLE_LAYERS
    }
    relu["stats"] = {
        (src, L): field_stats(phi(arr[L], "relu"), dtheta)
        for src, arr in (("network", relu["pre"]), ("mean_field", relu["gp_pre"]))
        for L in EXAMPLE_LAYERS
    }
    for (src, L), st in relu["stats"].items():
        print(f"  {src:10s} L={L}: mean #fields={st['n_fields'].mean():.2f}  "
              f"median width={np.median(st['widths']):.3f}  median gap={np.median(st['gaps']):.3f}")
    return res


def pick_examples(pre: np.ndarray, n: int, rng) -> np.ndarray:
    """Random units that are active somewhere on the arc (>= 1 field)."""
    active = np.flatnonzero(phi(pre, "relu").max(axis=1) > 1e-9)
    return pre[rng.choice(active, size=n, replace=False)]


# ── drawing ─────────────────────────────────────────────────────────────────
def draw_schematic(ax) -> None:
    """Feed-forward network; hidden units coloured by layer (shared paper_style cartoon)."""
    ps.draw_network(ax, layers=(1, 2, None, 10), depth_range=ps.LAYER_RANGE)


def draw_layer_colorbar(fig, rect) -> None:
    ps.depth_strip(fig.add_axes(rect), 1, 10, [1, 4, 8, 10])


def draw_correlation(ax, delta, data, title, show_legend):
    for L in data["layers"]:
        color = ps.layer_color(L)
        ax.plot(delta, data["sim_rho"][L], color=color, lw=1.0)
        ax.plot(delta, data["mf_rho"][L], color=color, lw=1.0, ls=(0, (3, 2)))
    ax.set_xlim(0, THETA_MAX)
    ps.pi_ticks(ax, "x")
    ax.set_xlabel(r"Input separation $\Delta\theta$")
    ax.set_title(title)
    if show_legend:
        ax.legend(
            handles=[
                Line2D([], [], color="0.1", lw=1.0, label="Network\nsimulation"),
                Line2D([], [], color="0.1", lw=1.0, ls=(0, (3, 2)), label="Mean-field\nprediction"),
            ],
            loc="center right", handlelength=1.6, bbox_to_anchor=(1.04, 0.64), labelspacing=0.6,
        )


def draw_half_width(ax, res):
    delta = res["delta"]
    for act, label in (("tanh", "tanh"), ("relu", "ReLU")):
        d = res[act]
        layers = np.array(d["layers"])
        sim = [half_width(delta, d["sim_rho"][L]) for L in layers]
        mf = [half_width(delta, d["mf_rho"][L]) for L in layers]
        c = NONLIN_COLORS[act]
        ax.plot(layers, sim, "-o", color=c, ms=2.8, lw=1.0)
        ax.plot(layers, mf, ls=(0, (3, 2)), marker="s", color=c, ms=2.8, lw=1.0, mfc="white")
        if act == "tanh":  # label above-right of the curve
            x_lab = 8.9
            ax.text(x_lab, np.interp(x_lab, layers, sim) + 0.1, label, color=c, ha="left", va="bottom", fontsize=7)
        else:  # label below-left of the curve
            x_lab = 3.4
            ax.text(x_lab, np.interp(x_lab, layers, sim) - 0.1, label, color=c, ha="right", va="top", fontsize=7)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_ylim(0, None)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$\Delta\theta_{1/2}$ (radians)")
    ax.set_title("Half-correlation width")


def _nice_tick(lim: float) -> float:
    """Largest 1/2/5 x 10^k value not exceeding 0.8 * lim."""
    target = 0.8 * lim
    base = 10 ** np.floor(np.log10(target))
    return max(m * base for m in (1, 2, 5) if m * base <= target)


def draw_traces(ax_pre, ax_act, theta, curves, ylim, show_ylabels):
    """Fig. 2e style: dashed preactivations above, filled activations below."""
    ax_pre.axhline(-RELU_BIAS, color="0.55", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    for curve, color in zip(curves, TRACE_COLORS):
        ax_pre.plot(theta, curve, color=color, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
        act = phi(curve, "relu")
        act = act / act.max() if act.max() > 0 else act
        ax_act.fill_between(theta, 0, act, color=color, alpha=ps.FILL_ALPHA, lw=0, zorder=2)
        ax_act.plot(theta, act, color=color, lw=0.9, zorder=3)
    tick = _nice_tick(ylim)
    ax_pre.set_ylim(-ylim, ylim)
    ax_pre.set_yticks([-tick, tick])
    ax_act.set_ylim(0, 1.08)
    ax_act.set_yticks([0, 1])
    for ax in (ax_pre, ax_act):
        ax.set_xlim(0, THETA_MAX)
        ps.pi_ticks(ax, "x")
    ax_pre.tick_params(labelbottom=False)
    if show_ylabels:
        ax_pre.set_ylabel("Preact.", fontsize=7)
        ax_act.set_ylabel("Activation", fontsize=7)
        for ax in (ax_pre, ax_act):  # align labels regardless of tick-label width
            ax.yaxis.set_label_coords(-0.115, 0.5)


def draw_histograms(axes, legend_ax, stats):
    specs = (
        ("n_fields", np.arange(-0.5, 12.5, 1.0), "# Fields"),
        ("widths", np.linspace(0, 1.2, 25), "Field width (radians)"),
        ("gaps", np.linspace(0, 2.4, 25), "Gap width (radians)"),
    )
    for ax, (key, bins, xlabel) in zip(axes, specs):
        for L in EXAMPLE_LAYERS:
            color = ps.layer_color(L)
            ax.hist(stats[("network", L)][key], bins=bins, density=True, color=color, alpha=0.65)
            # mean-field prediction: darker shade of the layer colour so the
            # dashed outline stays visible on top of the filled bars
            ax.hist(stats[("mean_field", L)][key], bins=bins, density=True, histtype="step",
                    color=ps.darker(color, 0.55), lw=1.2, ls=(0, (3, 1.5)))
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(xlabel)
        ax.set_xticks({"n_fields": [0, 5, 10], "widths": [0, 0.5, 1.0], "gaps": [0, 1, 2]}[key])
    axes[0].set_ylabel("Prob. density")
    handles = [Patch(color=ps.layer_color(L), alpha=0.65, label=f"Layer {L}") for L in EXAMPLE_LAYERS]
    handles += [
        Patch(color="0.6", label="Network\nsimulation"),
        Line2D([], [], color="0.2", lw=1.2, ls=(0, (3, 1.5)), label="Mean-field\nprediction"),
    ]
    legend_ax.legend(handles=handles, loc="center left", labelspacing=0.8, handlelength=1.6)
    legend_ax.axis("off")


def plot(res: dict) -> None:
    ps.apply()
    W, H = ps.FIG_WIDTH_IN, 6.1
    fig = plt.figure(figsize=(W, H))

    def add(x, top, w, h):
        """Axes from left/top/width/height in inches (top measured from figure top)."""
        return fig.add_axes((x / W, 1 - (top + h) / H, w / W, h / H))

    # row 1 ─ a b c d
    r1_top, r1_h = 0.22, 1.18
    ax_a = add(0.02, r1_top - 0.08, 1.62, 1.17)
    draw_schematic(ax_a)
    draw_layer_colorbar(fig, ((0.35) / W, 1 - (r1_top + 1.32) / H, 1.05 / W, 0.07 / H))
    ax_b = add(2.07, r1_top, 1.33, r1_h)
    ax_c = add(3.67, r1_top, 1.33, r1_h)
    ax_d = add(5.62, r1_top, 1.3, r1_h)
    draw_correlation(ax_b, res["delta"], res["tanh"], "tanh", show_legend=False)
    ax_b.set_ylim(-1.05, 1.05)
    ax_b.set_yticks([-1, 0, 1])
    ax_b.set_ylabel("Preactivation\ncorrelation")
    draw_correlation(ax_c, res["delta"], res["relu"], "ReLU", show_legend=True)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_yticks([0, 0.5, 1])
    draw_half_width(ax_d, res)

    # row 2 ─ e f
    relu = res["relu"]
    theta = res["theta"]
    rng = np.random.default_rng(11)
    examples = {
        "mean_field": {L: pick_examples(relu["gp_pre"][L], N_EXAMPLES, rng) for L in EXAMPLE_LAYERS},
        "network": {L: pick_examples(relu["pre"][L], N_EXAMPLES, rng) for L in EXAMPLE_LAYERS},
    }
    # shared preactivation scale per layer, so e and f are directly comparable
    ylims = {
        L: 1.1 * max(np.abs(examples[s][L]).max() for s in examples) for L in EXAMPLE_LAYERS
    }
    r2_top = 2.12
    pre_h, act_h, inner, outer = 0.4, 0.5, 0.05, 0.2
    for col, (src, x0, title) in enumerate((
        ("mean_field", 0.72, "Mean-field prediction"),
        ("network", 4.0, "Network simulation"),
    )):
        top = r2_top
        for k, L in enumerate(EXAMPLE_LAYERS):
            ax_pre = add(x0, top, 2.92, pre_h)
            ax_act = add(x0, top + pre_h + inner, 2.92, act_h)
            draw_traces(ax_pre, ax_act, theta, examples[src][L], ylims[L], show_ylabels=col == 0)
            if k == 0:
                ax_pre.set_title(title)
            else:
                ax_act.set_xlabel("Position on input manifold (radians)")
            if k == 0:
                ax_act.tick_params(labelbottom=False)
            if col == 0:
                y_mid = 1 - (top + 0.5 * (pre_h + inner + act_h)) / H
                fig.text(0.04 / W, y_mid, f"Layer {L}", rotation=90, ha="left", va="center",
                         fontsize=8, color=ps.layer_color(L))
            top += pre_h + inner + act_h + outer

    # row 3 ─ g
    r3_top, r3_h = 4.86, 0.82
    axes_g = [add(x, r3_top, 1.5, r3_h) for x in (0.72, 2.72, 4.72)]
    legend_ax = add(6.25, r3_top, 0.8, r3_h)
    draw_histograms(axes_g, legend_ax, relu["stats"])

    # panel letters (aligned per row)
    y1 = 1 - 0.1 / H
    for letter, x in (("a", 0.0), ("b", 1.6), ("c", 3.38), ("d", 5.15)):
        ps.letter_at(fig, x / W, y1 - 0.12 / H, letter)
    ps.letter_at(fig, 0.0, 1 - (r2_top - 0.02) / H, "e")
    ps.letter_at(fig, 3.62 / W, 1 - (r2_top - 0.02) / H, "f")
    ps.letter_at(fig, 0.0, 1 - (r3_top - 0.08) / H, "g")

    os.makedirs(_OUT_DIR, exist_ok=True)
    ps.save(fig, OUT_STEM)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="wider networks and more seeds")
    args = parser.parse_args()
    res = compute(full=args.full)
    plot(res)


if __name__ == "__main__":
    main()
