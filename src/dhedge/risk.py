"""Tail-risk statistics for a P&L distribution (losses are negative P&L)."""

from __future__ import annotations

import numpy as np


def value_at_risk(pnl, level: float = 0.99) -> float:
    """VaR at ``level``, reported as a positive loss."""
    return float(-np.quantile(np.asarray(pnl), 1.0 - level))


def expected_shortfall(pnl, level: float = 0.99) -> float:
    """Average loss beyond the VaR, reported as a positive number."""
    pnl = np.asarray(pnl)
    cutoff = np.quantile(pnl, 1.0 - level)
    return float(-pnl[pnl <= cutoff].mean())
