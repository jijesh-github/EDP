import numpy as np
import pandas as pd
from scipy.stats import nbinom


def design_matrix(dates, t0, annual_K: int) -> np.ndarray:
    """Build regression matrix with intercept, day-of-week dummies, and Fourier terms."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    t0_ts = pd.Timestamp(t0)

    # Intercept column represents baseline log-count on the reference day (Monday).
    columns = [np.ones(len(idx), dtype=float)]

    # Add dummy columns for Tuesday (1) through Sunday (6); Monday (0) is the
    # omitted reference category to avoid collinearity with the intercept.
    for dow in range(1, 7):
        columns.append((idx.day_of_week == dow).astype(float))

    # Add smooth yearly sine/cosine pairs so the model learns seasonality.
    t_years = (idx - t0_ts).days.to_numpy(dtype=float) / 365.25
    for k in range(1, annual_K + 1):
        angle = 2.0 * np.pi * k * t_years
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))

    return np.column_stack(columns)


def irls(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    weights: np.ndarray,
    iters: int = 30,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Fit an NB2 (or Poisson when alpha=0) log-link GLM by IRLS."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_base = np.asarray(weights, dtype=float)

    # Start from the weighted mean count (floored at 0.05 so log(mu) stays finite).
    w_sum = w_base.sum()
    y_mean = float((w_base @ y_arr) / w_sum) if w_sum > 0 else float(y_arr.mean())
    mu0 = max(y_mean, 0.05)
    eta = np.full(len(y_arr), np.log(mu0), dtype=float)
    mu = np.full(len(y_arr), mu0, dtype=float)

    beta = np.zeros(X_arr.shape[1], dtype=float)
    beta[0] = np.log(mu0)

    # Small ridge penalty prevents singular matrices when history is sparse.
    penalty = ridge * np.eye(X_arr.shape[1], dtype=float)

    for _ in range(iters):
        # NB2 IRLS weights down-weight high-variance counts as alpha grows.
        w = w_base * mu / (1.0 + alpha * mu)
        z = eta + (y_arr - mu) / mu

        # Compute X^T W X without forming a large diagonal matrix in memory.
        lhs = (X_arr.T * w) @ X_arr + penalty
        rhs = (X_arr.T * w) @ z
        new_beta = np.linalg.solve(lhs, rhs)

        # Clip linear predictor to [-8, 8] to prevent numerical overflow in exp().
        eta = np.clip(X_arr @ new_beta, -8.0, 8.0)
        mu = np.exp(eta)

        # Stop early once coefficients have converged.
        max_change = float(np.max(np.abs(new_beta - beta)))
        beta = new_beta
        if max_change < 1e-6:
            break

    return beta


def fit_nb(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Estimate NB2 coefficients and overdispersion alpha via two-stage IRLS."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(weights, dtype=float)

    # Stage 1: Poisson fit (alpha=0) with stronger ridge gives stable initial means.
    beta_pois = irls(X_arr, y_arr, alpha=0.0, weights=w_arr, ridge=1e-3)
    mu_pois = np.exp(np.clip(X_arr @ beta_pois, -8.0, 8.0))

    # Stage 2: estimate overdispersion from excess variance beyond Poisson (Var = mu + alpha*mu^2).
    active = w_arr > 0
    denom = float(np.sum(mu_pois[active] ** 2))
    if denom > 0:
        raw_alpha = float(
            np.sum((y_arr[active] - mu_pois[active]) ** 2 - mu_pois[active]) / denom
        )
    else:
        raw_alpha = 0.02
    alpha = float(np.clip(raw_alpha, 0.02, 2.0))

    # Stage 3: refit the regression using the estimated overdispersion alpha.
    beta_nb = irls(X_arr, y_arr, alpha=alpha, weights=w_arr)
    return beta_nb, alpha


def nb_tail_prob(y: float, mu: float, alpha: float) -> float:
    """Return upper-tail probability P(Y >= y) for NB2(mean=mu, var=mu + alpha*mu^2)."""
    # Convert (mu, alpha) to scipy's (n=r, p) parameterization of Negative Binomial.
    r = 1.0 / alpha
    p = r / (r + mu)
    return float(nbinom.sf(y - 1, r, p))


def detect_nb_cusum(
    series: pd.Series,
    min_history: int = 56,
    refit_every: int = 7,
    annual_after: int = 365,
    annual_K: int = 2,
    p_threshold: float = 0.01,
    min_count: int = 1,
    cusum_k: float = 0.5,
    cusum_h: float = 4.0,
    exclude_flagged: bool = True,
) -> pd.DataFrame:
    """Walk forward day-by-day using past-only NB2 regression + tail-p and CUSUM alerts."""
    dates = pd.DatetimeIndex(pd.to_datetime(series.index))
    observed = series.to_numpy(dtype=float)
    n = len(observed)

    expected = np.full(n, np.nan, dtype=float)
    alphas = np.full(n, np.nan, dtype=float)
    p_values = np.full(n, np.nan, dtype=float)
    cusums = np.full(n, np.nan, dtype=float)
    alert_p = np.zeros(n, dtype=bool)
    alert_cusum = np.zeros(n, dtype=bool)
    alert = np.zeros(n, dtype=bool)

    if n == 0:
        return pd.DataFrame(
            {
                "observed": observed,
                "expected": expected,
                "alpha": alphas,
                "p_value": p_values,
                "cusum": cusums,
                "alert_p": alert_p,
                "alert_cusum": alert_cusum,
                "alert": alert,
            },
            index=dates,
        )

    t0 = dates[0]
    coefs = np.array([], dtype=float)
    alpha = 0.02
    active_K = 0
    prev_cusum = 0.0

    # Walk forward strictly day by day so no future observation can ever leak backward.
    for t in range(min_history, n):
        # Refit periodically on strictly earlier days to keep baselines current and fast.
        if (t - min_history) % refit_every == 0:
            hist_dates = dates[:t]
            hist_y = observed[:t]

            # Enable seasonal harmonics only after enough history (default 1 full year).
            active_K = annual_K if t >= annual_after else 0
            X_hist = design_matrix(hist_dates, t0, active_K)

            # Exclude previously flagged outbreak days so past surges do not inflate
            # future baselines; fall back to equal weights if too few clean days remain.
            if exclude_flagged:
                weights = (~alert[:t]).astype(float)
                if weights.sum() < 28:
                    weights = np.ones(t, dtype=float)
            else:
                weights = np.ones(t, dtype=float)

            coefs, alpha = fit_nb(X_hist, hist_y, weights)

        # Predict today's expected count using the coefficients fitted on past days only.
        x_row = design_matrix(dates[t : t + 1], t0, active_K)[0]
        mu = float(np.exp(np.clip(x_row @ coefs, -8.0, 8.0)))
        y_t = observed[t]

        # Sudden single-day spike check via exact NB2 upper-tail probability.
        pval = nb_tail_prob(y_t, mu, alpha)
        is_alert_p = bool((pval < p_threshold) and (y_t >= min_count))

        # Gradual sustained rise check via standardized one-sided CUSUM.
        sd = float(np.sqrt(mu + alpha * mu * mu))
        residual = (y_t - mu) / sd
        c_val = max(0.0, prev_cusum + residual - cusum_k)
        is_alert_cusum = bool(c_val > cusum_h)

        # Record the triggering CUSUM value before resetting so charts show the peak.
        expected[t] = mu
        alphas[t] = alpha
        p_values[t] = pval
        cusums[t] = c_val
        alert_p[t] = is_alert_p
        alert_cusum[t] = is_alert_cusum
        is_alert = is_alert_p or is_alert_cusum
        alert[t] = is_alert

        # Reset CUSUM after it triggers so one surge does not keep firing indefinitely.
        prev_cusum = 0.0 if is_alert_cusum else c_val

    return pd.DataFrame(
        {
            "observed": observed,
            "expected": expected,
            "alpha": alphas,
            "p_value": p_values,
            "cusum": cusums,
            "alert_p": alert_p,
            "alert_cusum": alert_cusum,
            "alert": alert,
        },
        index=dates,
    )
