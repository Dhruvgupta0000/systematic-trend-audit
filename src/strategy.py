"""
Cross-Asset 4H Volatility-Targeted Trend & Breakout Strategy.

Design Principles (Zero Per-Asset Optimization):
1. Same exact signal model, lookbacks, volatility estimator, and risk cap
   applied uniformly across all 8 instruments and 4 asset classes.
2. Strictly causal execution: signals computed at bar t close are executed at
   bar t+1 open (zero intra-bar or future-bar leakage).
3. Equal risk-budgeting across asset classes (25% FX, 25% Commodities,
   25% Equity Indices, 25% Crypto) + causal portfolio-level vol targeting.
4. Explicit trade-rebalance buffer (20%) to minimize spread/slippage churn.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    asset_class: str
    round_trip_cost_bps: float  # Conservative 1x all-in RT cost (spread + commission + slippage)
    bars_per_year: float        # Trading bars per year (~252*6 TradFi, 365*6 Crypto)


UNIVERSE: Dict[str, InstrumentSpec] = {
    "EURUSD": InstrumentSpec("EURUSD", "FX",          1.5,  252.0 * 6.0),
    "USDJPY": InstrumentSpec("USDJPY", "FX",          2.0,  252.0 * 6.0),
    "XAUUSD": InstrumentSpec("XAUUSD", "Commodities", 4.0,  252.0 * 6.0),
    "USOIL":  InstrumentSpec("USOIL",  "Commodities", 6.0,  252.0 * 6.0),
    "NAS100": InstrumentSpec("NAS100", "Indices",     3.0,  252.0 * 6.0),
    "SPX500": InstrumentSpec("SPX500", "Indices",     2.5,  252.0 * 6.0),
    "BTCUSD": InstrumentSpec("BTCUSD", "Crypto",      10.0, 365.0 * 6.0),
    "ETHUSD": InstrumentSpec("ETHUSD", "Crypto",      12.0, 365.0 * 6.0),
}

# Canonical Carver-style EWMAC forecast scalars so avg(|forecast|) ~ 1.0 before [-2, +2] cap
EWMAC_SCALARS: Dict[Tuple[int, int], float] = {
    (32, 128):  3.20,
    (48, 192):  2.79,
    (64, 256):  2.35,
    (96, 384):  1.91,
    (128, 512): 1.65,
}


@dataclass(frozen=True)
class StrategyConfig:
    ewmac_pairs: Tuple[Tuple[int, int], ...] = ((48, 192), (96, 384))
    donchian_len: int = 120
    target_ann_vol: float = 0.12
    rebalance_buffer: float = 0.20
    max_instrument_leverage: float = 2.0
    execution_delay_bars: int = 1  # 1 = standard next-bar open fill; 2 = +4h delayed stress test


def load_4h_data(data_dir: str, symbols: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """Load compressed 4H OHLCV CSV files sorted cleanly by UTC timestamp."""
    out: Dict[str, pd.DataFrame] = {}
    for sym in (symbols or list(UNIVERSE.keys())):
        path = os.path.join(data_dir, f"{sym}_4h.csv.gz")
        df = pd.read_csv(path, parse_dates=["timestamp_utc"])
        df = df.set_index("timestamp_utc").sort_index()
        out[sym] = df
    return out


def compute_instrument_signals_and_weights(
    bars: pd.DataFrame,
    spec: InstrumentSpec,
    cfg: StrategyConfig,
) -> pd.DataFrame:
    """
    Compute causal per-bar volatility, combined trend/breakout forecast, buffered
    target weight, open-to-open return, and realized transaction costs.
    """
    o = bars["o"].astype(float)
    h = bars["h"].astype(float)
    l = bars["l"].astype(float)
    c = bars["c"].astype(float)

    # Return earned from bar t open to bar t+1 open (zero lookahead when weighted by signal from <= t-1 close)
    open_ret = o.shift(-1) / o - 1.0
    cc_ret = c.pct_change()

    # Blended fast/slow EWMA volatility floor-clamped to avoid leverage blowups in dead regimes
    vol_fast = cc_ret.ewm(span=120, min_periods=40).std()
    vol_slow = cc_ret.ewm(span=720, min_periods=120).std().fillna(vol_fast)
    bar_vol = (0.70 * vol_fast + 0.30 * vol_slow).clip(lower=0.0008)
    ann_vol = bar_vol * np.sqrt(spec.bars_per_year)
    price_vol = bar_vol * c

    forecasts = []
    for fast, slow in cfg.ewmac_pairs:
        ema_f = c.ewm(span=fast, min_periods=fast).mean()
        ema_s = c.ewm(span=slow, min_periods=slow).mean()
        scalar = EWMAC_SCALARS.get((fast, slow), 2.40)
        fc = (((ema_f - ema_s) / price_vol) * scalar).clip(-2.0, 2.0)
        forecasts.append(fc)

    if cfg.donchian_len > 0:
        hi = h.rolling(cfg.donchian_len, min_periods=cfg.donchian_len // 2).max()
        lo = l.rolling(cfg.donchian_len, min_periods=cfg.donchian_len // 2).min()
        mid = 0.5 * (hi + lo)
        rng = (hi - lo).replace(0.0, np.nan)
        fc_don = (4.0 * (c - mid) / rng).clip(-2.0, 2.0)
        forecasts.append(fc_don)

    combined_fc = sum(forecasts) / float(len(forecasts))

    # Strict execution lag: forecast & volatility observed at <= t - delay execute at open[t]
    delay = max(1, int(cfg.execution_delay_bars))
    lag_fc = combined_fc.shift(delay).fillna(0.0)
    lag_vol = ann_vol.shift(delay)
    raw_weight = (lag_fc * (cfg.target_ann_vol / lag_vol)).clip(
        -cfg.max_instrument_leverage, cfg.max_instrument_leverage
    ).fillna(0.0)

    # Apply rebalance hysteresis buffer sequentially (purely causal)
    wv = raw_weight.to_numpy(dtype=float)
    buf_w = np.zeros(len(wv), dtype=float)
    cur_w = 0.0
    for i in range(len(wv)):
        tgt = wv[i]
        if abs(tgt - cur_w) > max(cfg.rebalance_buffer * abs(cur_w), 0.03):
            cur_w = tgt
        buf_w[i] = cur_w

    weight = pd.Series(buf_w, index=bars.index, name="weight")
    delta_w = (weight - weight.shift(1).fillna(0.0)).abs()

    return pd.DataFrame(
        {
            "open_ret": open_ret,
            "weight": weight,
            "delta_w": delta_w,
            "raw_weight": raw_weight,
            "forecast": combined_fc,
            "ann_vol": ann_vol,
        },
        index=bars.index,
    )
