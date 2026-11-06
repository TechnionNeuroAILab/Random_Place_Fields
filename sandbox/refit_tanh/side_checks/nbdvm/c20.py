def sample_inputs(x_pos, R, rng):
    # M input channels along the track (positions x channels): RBF correlation, variance 1.
    rho0 = np.exp(-0.5 * (np.abs(x_pos[:, None] - x_pos[None, :]) / R) ** 2)
    rho0 = 0.5 * (rho0 + rho0.T)
    rho0[np.diag_indices(len(x_pos))] = np.maximum(np.diag(rho0), 1e-10)
    evals, evecs = np.linalg.eigh(rho0)
    factor = evecs * np.sqrt(np.clip(evals, 0.0, None))           # factor @ factor.T = correlation
    return factor @ rng.standard_normal((len(x_pos), M_INPUT))


def sparse_weights(n_out, n_in, gain, rng):
    # Sparse hidden layer: each weight is present with probability Q and has value g*N(0,1)/sqrt(Q*n_in).
    mask = rng.random((n_out, n_in)) < Q_CONN
    rows, cols = np.nonzero(mask)
    vals = gain * rng.standard_normal(rows.size) / np.sqrt(Q_CONN * n_in)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def layer(h, w, rng):
    # preactivation (positions x units) = h @ w.T + bias
    x = np.asarray((w @ h.T).T) if sp.issparse(w) else h @ w.T
    return x + rng.normal(0.0, SIGMA_B, size=x.shape[1])


def simulate_network(x_pos, length_m, cfg, rng):
    # Rate maps of all N_HIDDEN units of the recorded layer of one random network.
    g = cfg["gain"]
    u = sample_inputs(x_pos, cfg["input_scale_m"], rng)
    x = layer(u, g * rng.standard_normal((N_HIDDEN, M_INPUT)) / np.sqrt(M_INPUT), rng)   # layer 1 (dense)
    for _ in range(2, cfg["layer"] + 1):                                                  # layers 2..D (sparse)
        x = layer(np.tanh(x), sparse_weights(N_HIDDEN, N_HIDDEN, g, rng), rng)
    rates = np.logaddexp(0.0, BETA * (x / g - cfg["eta"])) / BETA                           # soft threshold
    return RateMaps(length_m=float(length_m), path="network", x=x_pos, rates=rates.T,
                    cell_id=np.arange(N_HIDDEN), direction=np.zeros(N_HIDDEN, dtype=int))


def track_positions(length_m, n_bins):
    return (np.arange(n_bins) + 0.5) * (length_m / n_bins)
