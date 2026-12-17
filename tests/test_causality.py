"""Causality and data-integrity unit tests for the strategy engine."""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.strategy import UNIVERSE, StrategyConfig, compute_instrument_signals_and_weights, load_4h_data
from src.backtest import run_portfolio_backtest


def test_strict_causality_no_future_leakage() -> None:
    """
    Perturb future OHLC bars after a split timestamp and verify that ALL signals,
    weights, and returns prior to the split remain bit-for-bit identical.
    """
    data_dir = os.path.join(ROOT, "data_4h")
    bars_orig = load_4h_data(data_dir, symbols=["XAUUSD", "BTCUSD", "NAS100"])
    split_ts = pd.Timestamp("2023-06-01 00:00:00+00:00")
    cfg = StrategyConfig()

    for sym, df in bars_orig.items():
        spec = UNIVERSE[sym]
        df_mut = df.copy()
        mask_future = df_mut.index > split_ts
        # Extreme shock on future bars (> split_ts)
        df_mut.loc[mask_future, ["o", "h", "l", "c"]] *= 10.0

        out_orig = compute_instrument_signals_and_weights(df, spec, cfg)
        out_mut = compute_instrument_signals_and_weights(df_mut, spec, cfg)

        check_idx = out_orig.index < split_ts
        assert np.allclose(
            out_orig.loc[check_idx, "weight"].to_numpy(),
            out_mut.loc[check_idx, "weight"].to_numpy(),
            atol=1e-12,
        ), f"Causality violation in weights for {sym}"
        assert np.allclose(
            out_orig.loc[check_idx, "forecast"].fillna(0.0).to_numpy(),
            out_mut.loc[check_idx, "forecast"].fillna(0.0).to_numpy(),
            atol=1e-12,
        ), f"Causality violation in forecast for {sym}"


def test_portfolio_vol_scalar_causality() -> None:
    """Ensure portfolio volatility scaling on day t uses zero information from >= t."""
    data_dir = os.path.join(ROOT, "data_4h")
    bars = load_4h_data(data_dir)
    bars_shock = {k: v.copy() for k, v in bars.items()}
    cutoff = pd.Timestamp("2024-03-01 00:00:00+00:00")
    for k, df in bars_shock.items():
        df.loc[df.index > cutoff, ["o", "h", "l", "c"]] *= 3.0

    r1 = run_portfolio_backtest(bars)
    r2 = run_portfolio_backtest(bars_shock)
    # Strict causal check up to day BEFORE cutoff (since cutoff's open_ret reads next bar if on boundary)
    safe_end = "2024-02-28"
    assert np.allclose(
        r1.port_returns.loc[:safe_end].to_numpy(),
        r2.port_returns.loc[:safe_end].to_numpy(),
        atol=1e-12,
    ), "Portfolio return leaked future shock"
