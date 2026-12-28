"""Pure NumPy/SciPy survival metrics, Breslow survival curves, calibration, and tests."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2


def concordance_index(
    event_times: np.ndarray,
    risk_scores: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Compute Harrell's Concordance Index (C-index) for right-censored survival data.

    Higher ``risk_scores`` indicate higher predicted hazard (shorter survival).

    Citation:
        Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., & Rosati, R. A.
        (1982). Evaluating the yield of medical tests. JAMA, 247(18), 2543-2546.
    """
    times = np.asarray(event_times, dtype=np.float64)
    risks = np.asarray(risk_scores, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)

    if not (times.shape == risks.shape == events.shape):
        raise ValueError("event_times, risk_scores, and event_observed must have identical shapes.")

    concordant = 0.0
    permissible = 0.0

    for i in np.flatnonzero(events == 1):
        comparable = (times > times[i]) | ((times == times[i]) & (events == 0))
        comparable[i] = False
        if not np.any(comparable):
            continue

        diff = risks[i] - risks[comparable]
        permissible += float(diff.size)
        concordant += float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))

    if permissible == 0.0:
        return float("nan")
    return concordant / permissible


def kaplan_meier_curve(
    event_times: np.ndarray,
    event_observed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Kaplan-Meier survival curve and Greenwood standard errors.

    Returns:
        uniq_times: Sorted unique observed times (starting with 0.0).
        surv: Survival probability S(t) at each time.
        se: Greenwood standard error of S(t).
        at_risk: Number at risk immediately prior to each time.
    """
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)
    n = times.size
    if n == 0:
        return np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([0])

    uniq = np.unique(times)
    surv_vals = [1.0]
    se_vals = [0.0]
    risk_vals = [n]
    t_vals = [0.0]

    s = 1.0
    greenwood_sum = 0.0
    for t in uniq:
        n_risk = int(np.sum(times >= t))
        d_ev = int(np.sum((times == t) & (events == 1)))
        if n_risk > 0 and d_ev > 0:
            s *= 1.0 - (d_ev / float(n_risk))
            if n_risk > d_ev:
                greenwood_sum += d_ev / float(n_risk * (n_risk - d_ev))
        t_vals.append(float(t))
        surv_vals.append(float(s))
        se_vals.append(float(s * np.sqrt(max(0.0, greenwood_sum))))
        risk_vals.append(n_risk)

    return (
        np.asarray(t_vals, dtype=np.float64),
        np.asarray(surv_vals, dtype=np.float64),
        np.asarray(se_vals, dtype=np.float64),
        np.asarray(risk_vals, dtype=np.int64),
    )


def _eval_step_curve(
    curve_times: np.ndarray,
    curve_vals: np.ndarray,
    query_times: np.ndarray,
    left_continuous: bool = False,
) -> np.ndarray:
    """Evaluate a right- or left-continuous step function at ``query_times``."""
    side = "left" if left_continuous else "right"
    idx = np.searchsorted(curve_times, np.asarray(query_times, dtype=np.float64), side=side) - 1
    idx = np.clip(idx, 0, curve_vals.size - 1)
    return curve_vals[idx]


def fit_censoring_km(
    train_times: np.ndarray,
    train_events: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Kaplan-Meier survival function G(t) = P(C > t) for the censoring distribution."""
    censor_events = 1 - np.asarray(train_events, dtype=np.int64)
    t_g, g_vals, _, _ = kaplan_meier_curve(train_times, censor_events)
    return t_g, g_vals


def uno_c_index(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    test_risks: np.ndarray,
    min_g: float = 0.05,
) -> float:
    """Compute Uno's IPCW C-index using the training censoring distribution G(t).

    Citation:
        Uno, H., Cai, T., Pencina, M. J., D'Agostino, R. B., & Wei, L. J. (2011).
        On the C-statistics for evaluating overall adequacy of risk prediction
        procedures with censored survival data. Statistics in Medicine, 30(10), 1105-1117.
    """
    t_test = np.asarray(test_times, dtype=np.float64)
    e_test = np.asarray(test_events, dtype=np.int64)
    r_test = np.asarray(test_risks, dtype=np.float64)

    t_g, g_vals = fit_censoring_km(train_times, train_events)
    g_at_t_minus = _eval_step_curve(t_g, g_vals, t_test, left_continuous=True)

    num = 0.0
    den = 0.0
    for i in np.flatnonzero(e_test == 1):
        if g_at_t_minus[i] < min_g:
            continue
        comparable = t_test > t_test[i]
        if not np.any(comparable):
            continue
        w_i = 1.0 / (g_at_t_minus[i] ** 2)
        diff = r_test[i] - r_test[comparable]
        den += w_i * float(diff.size)
        num += w_i * (float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0)))

    if den == 0.0:
        return float("nan")
    return num / den


def breslow_survival_at_times(
    train_times: np.ndarray,
    train_events: np.ndarray,
    train_risks: np.ndarray,
    query_risks: np.ndarray,
    eval_times: np.ndarray,
) -> np.ndarray:
    """Compute Breslow Cox survival probabilities S(t | x) at ``eval_times``.

    Citation:
        Breslow, N. E. (1972). Contribution to discussion of paper by D. R. Cox.
        Journal of the Royal Statistical Society: Series B, 34(2), 216-217.
    """
    t_tr = np.asarray(train_times, dtype=np.float64)
    e_tr = np.asarray(train_events, dtype=np.int64)
    r_tr = np.asarray(train_risks, dtype=np.float64)
    r_q = np.asarray(query_risks, dtype=np.float64)
    times_q = np.asarray(eval_times, dtype=np.float64)

    # Shift risk scores by training median for numerical stability in exp().
    shift = float(np.median(r_tr))
    exp_tr = np.exp(np.clip(r_tr - shift, -30.0, 30.0))
    exp_q = np.exp(np.clip(r_q - shift, -30.0, 30.0))

    event_times = np.unique(t_tr[e_tr == 1])
    if event_times.size == 0:
        return np.ones((r_q.size, times_q.size), dtype=np.float64)

    dh0 = np.zeros(event_times.size, dtype=np.float64)
    for idx, t in enumerate(event_times):
        d_m = float(np.sum((t_tr == t) & (e_tr == 1)))
        risk_sum = float(np.sum(exp_tr[t_tr >= t]))
        dh0[idx] = d_m / max(risk_sum, 1e-12)

    h0_times = np.concatenate(([0.0], event_times))
    h0_cum = np.concatenate(([0.0], np.cumsum(dh0)))
    h0_at_q = _eval_step_curve(h0_times, h0_cum, times_q, left_continuous=False)

    surv = np.exp(-np.outer(exp_q, h0_at_q))
    return np.clip(surv, 0.0, 1.0)


def interpolate_survival_grid(
    patient_times: np.ndarray,
    patient_surv: np.ndarray,
    grid_times: np.ndarray,
) -> np.ndarray:
    """Piecewise-linearly interpolate per-patient survival curves onto ``grid_times``.

    Anchors every curve at ``(t=0.0, S=1.0)`` and enforces monotonic non-increasing S(t).

    Args:
        patient_times: Shape ``(N, K)`` positive evaluation times for each patient.
        patient_surv: Shape ``(N, K)`` predicted survival probabilities S(t_k).
        grid_times: Shape ``(M,)`` common positive evaluation times.
    """
    n = patient_surv.shape[0]
    grid = np.asarray(grid_times, dtype=np.float64)
    out = np.empty((n, grid.size), dtype=np.float64)

    for i in range(n):
        xp = np.concatenate(([0.0], np.asarray(patient_times[i], dtype=np.float64)))
        fp = np.concatenate(([1.0], np.clip(np.asarray(patient_surv[i], dtype=np.float64), 0.0, 1.0)))
        fp = np.minimum.accumulate(fp)
        # Ensure strictly non-decreasing x for np.interp.
        order = np.argsort(xp, kind="mergesort")
        out[i] = np.interp(grid, xp[order], fp[order], left=1.0, right=fp[order][-1])
    return out


def ipcw_brier_scores(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    surv_probs: np.ndarray,
    eval_times: np.ndarray,
    min_g: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute time-dependent IPCW Brier scores BS(t) (Graf et al., 1999)."""
    t_test = np.asarray(test_times, dtype=np.float64)
    e_test = np.asarray(test_events, dtype=np.int64)
    s_mat = np.asarray(surv_probs, dtype=np.float64)
    times = np.asarray(eval_times, dtype=np.float64)

    t_g, g_vals = fit_censoring_km(train_times, train_events)
    g_at_ti = np.clip(_eval_step_curve(t_g, g_vals, t_test, left_continuous=True), min_g, 1.0)
    g_at_grid = _eval_step_curve(t_g, g_vals, times, left_continuous=False)

    valid_mask = g_at_grid >= min_g
    if not np.any(valid_mask):
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    valid_times = times[valid_mask]
    s_valid = s_mat[:, valid_mask]
    g_valid = np.clip(g_at_grid[valid_mask], min_g, 1.0)

    bs_list = []
    for k, t in enumerate(valid_times):
        s_t = s_valid[:, k]
        case_mask = (t_test <= t) & (e_test == 1)
        ctrl_mask = t_test > t

        score = np.zeros_like(t_test, dtype=np.float64)
        score[case_mask] = ((0.0 - s_t[case_mask]) ** 2) / g_at_ti[case_mask]
        score[ctrl_mask] = ((1.0 - s_t[ctrl_mask]) ** 2) / g_valid[k]
        bs_list.append(float(np.mean(score)))

    return valid_times, np.asarray(bs_list, dtype=np.float64)


def ipcw_integrated_brier_score(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    surv_probs: np.ndarray,
    eval_times: np.ndarray,
    min_g: float = 0.05,
) -> float:
    """Compute IPCW Integrated Brier Score (IBS) over valid evaluation times."""
    valid_times, bs = ipcw_brier_scores(
        train_times, train_events, test_times, test_events, surv_probs, eval_times, min_g=min_g
    )
    if valid_times.size < 2 or valid_times[-1] <= valid_times[0]:
        return float("nan")
    area = float(np.trapezoid(bs, valid_times))
    return area / float(valid_times[-1] - valid_times[0])


def hosmer_lemeshow_1cal(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    surv_at_t: np.ndarray,
    t_star: float,
    n_bins: int = 5,
) -> Dict[str, object]:
    """Compute D'Agostino-Nam 1-calibration test and ECE at fixed time ``t_star``.

    Citation:
        D'Agostino, R. B., & Nam, B.-H. (2003). Evaluation of the performance of
        survival analysis models: discrimination and calibration measures.
        Handbook of Statistics, 23, 1-25.
    """
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)
    pred_surv = np.clip(np.asarray(surv_at_t, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred_ev = 1.0 - pred_surv

    n = times.size
    g_bins = min(n_bins, max(3, n // 20))
    order = np.argsort(pred_ev)
    splits = np.array_split(order, g_bins)

    pred_means, obs_means, bin_sizes = [], [], []
    chi2_stat = 0.0
    used_bins = 0

    for idx in splits:
        if idx.size < 5:
            continue
        p_bar = float(np.mean(pred_ev[idx]))
        t_km, s_km, _, _ = kaplan_meier_curve(times[idx], events[idx])
        s_obs = float(_eval_step_curve(t_km, s_km, np.array([t_star]))[0])
        obs_ev = 1.0 - s_obs

        pred_means.append(p_bar)
        obs_means.append(obs_ev)
        bin_sizes.append(int(idx.size))

        denom = max(p_bar * (1.0 - p_bar), 1e-4)
        chi2_stat += float(idx.size) * ((obs_ev - p_bar) ** 2) / denom
        used_bins += 1

    if used_bins < 2:
        return {
            "t_star": float(t_star),
            "chi2": float("nan"),
            "p_value": float("nan"),
            "ece": float("nan"),
            "pred_surv_bins": [],
            "obs_surv_bins": [],
        }

    p_val = float(chi2.sf(chi2_stat, df=max(1, used_bins - 1)))
    weights = np.asarray(bin_sizes, dtype=np.float64) / float(sum(bin_sizes))
    ece = float(np.sum(weights * np.abs(np.asarray(obs_means) - np.asarray(pred_means))))
    return {
        "t_star": float(t_star),
        "chi2": float(chi2_stat),
        "p_value": p_val,
        "ece": ece,
        "pred_surv_bins": [1.0 - x for x in pred_means],
        "obs_surv_bins": [1.0 - x for x in obs_means],
    }


def logrank_test(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    group_high: np.ndarray,
) -> Tuple[float, float]:
    """Two-sample Mantel-Haenszel log-rank test (High risk vs. Low risk)."""
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)
    grp = np.asarray(group_high, dtype=np.int64)

    if np.sum(grp == 1) < 2 or np.sum(grp == 0) < 2:
        return float("nan"), float("nan")

    uniq_ev_times = np.unique(times[events == 1])
    obs_1 = 0.0
    exp_1 = 0.0
    var_1 = 0.0

    for t in uniq_ev_times:
        n1 = float(np.sum((times >= t) & (grp == 1)))
        n0 = float(np.sum((times >= t) & (grp == 0)))
        n = n1 + n0
        if n <= 1.0:
            continue
        d1 = float(np.sum((times == t) & (events == 1) & (grp == 1)))
        d0 = float(np.sum((times == t) & (events == 1) & (grp == 0)))
        d = d1 + d0
        if d <= 0.0:
            continue

        obs_1 += d1
        exp_1 += d * (n1 / n)
        var_1 += (n1 * n0 * d * (n - d)) / (n * n * (n - 1.0))

    if var_1 <= 1e-12:
        return float("nan"), float("nan")
    stat = ((obs_1 - exp_1) ** 2) / var_1
    return float(stat), float(chi2.sf(stat, df=1))


def univariate_cox_hr(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    group_high: np.ndarray,
) -> Tuple[float, float, float]:
    """Fit univariate Cox PH on binary High/Low risk group -> (HR, CI_low, CI_high)."""
    times = np.asarray(event_times, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.float64)
    x = np.asarray(group_high, dtype=np.float64)

    if np.sum(events) < 2 or np.sum(x == 1) < 2 or np.sum(x == 0) < 2:
        return float("nan"), float("nan"), float("nan")

    order = np.argsort(-times, kind="mergesort")
    t_s, e_s, x_s = times[order], events[order], x[order]
    n = t_s.size

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = t_s[1:] != t_s[:-1]
    group_ends = np.append(np.flatnonzero(change)[1:] - 1, n - 1)
    right_end = group_ends[np.cumsum(change) - 1]

    def nll_and_grad(b_arr: np.ndarray) -> Tuple[float, np.ndarray]:
        b = float(np.clip(b_arr[0], -10.0, 10.0))
        eta = b * x_s
        exp_eta = np.exp(eta - np.max(eta))
        s0 = np.cumsum(exp_eta)[right_end]
        s1 = np.cumsum(exp_eta * x_s)[right_end]
        nll = -np.sum(e_s * (eta - np.max(eta) - np.log(s0))) + 1e-4 * 0.5 * b * b
        grad = -np.sum(e_s * (x_s - s1 / s0)) + 1e-4 * b
        return float(nll), np.array([grad], dtype=np.float64)

    res = minimize(nll_and_grad, np.zeros(1), method="BFGS", jac=True)
    beta = float(np.clip(res.x[0], -10.0, 10.0))

    exp_eta = np.exp(beta * x_s - np.max(beta * x_s))
    s0 = np.cumsum(exp_eta)[right_end]
    s1 = np.cumsum(exp_eta * x_s)[right_end]
    s2 = np.cumsum(exp_eta * x_s * x_s)[right_end]
    info = float(np.sum(e_s * (s2 / s0 - (s1 / s0) ** 2)))
    if info <= 1e-8:
        return float(np.exp(beta)), float("nan"), float("nan")

    se = 1.0 / np.sqrt(info)
    return float(np.exp(beta)), float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))
