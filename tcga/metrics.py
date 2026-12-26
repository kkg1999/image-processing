"""Survival evaluation metrics implemented in pure NumPy (OS-invariant)."""

from __future__ import annotations

import numpy as np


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
        DOI: 10.1001/jama.1982.03320430047030
    """
    times = np.asarray(event_times, dtype=np.float64)
    risks = np.asarray(risk_scores, dtype=np.float64)
    events = np.asarray(event_observed, dtype=np.int64)

    if not (times.shape == risks.shape == events.shape):
        raise ValueError("event_times, risk_scores, and event_observed must have identical shapes.")

    concordant = 0.0
    permissible = 0.0

    event_indices = np.flatnonzero(events == 1)
    for i in event_indices:
        # Comparable pairs: patient j survived strictly longer than uncensored patient i,
        # or was censored at the exact same time as patient i's event.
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
