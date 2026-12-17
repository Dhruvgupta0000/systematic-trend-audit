"""
Audit-grade portfolio backtester & metric suite for Cross-Asset 4H Trend Strategy.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os
import numpy as np
import pandas as pd

from .strategy import (
    UNIVERSE,
    InstrumentSpec,
    StrategyConfig,
    compute_instrument_signals_and_weights,
    load_4h_data,
)


ASSET_CLASS_GROUPS: Dict[str, List[str]] = {
    "FX":          ["EURUSD", "USDJPY"],
    "Commodities": ["XAUUSD", "USOIL"],
    "Indices":     ["NAS100", "SPX500"],
    "Crypto":      ["BTCUSD", "ETHUSD"],
}


@dataclass
class BacktestResult:
    port_returns: pd.Series
    raw_returns: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    vol_scalar: pd.Series
    per_symbol_daily: pd.DataFrame
    market_daily: pd.DataFrame
    gross_leverage_daily: pd.Series
    annual_turnover: Dict[str, float]
    cost_drag_ann_pct: Dict[str, float]


def run_portfolio_backtest(
    bars_by_sym: Dict[str, pd.DataFrame],
    cfg: Optional[StrategyConfig] = None,
    cost_multiplier: float = 1.0,
    start_date: str = "2018-04-01",
    end_date: str = "2026-12-16",
    symbols: Optional[List[str]] = None,
) -> BacktestResult:
    cfg = cfg or StrategyConfig()
    active_syms = symbols or [s for s in UNIVERSE if s in bars_by_sym]
    cal_idx = pd.date_range(start_date, end_date, freq="D", tz="UTC")

    rets_cal: Dict[str, pd.Series] = {}
    mkt_cal: Dict[str, pd.Series] = {}
    lev_cal: Dict[str, pd.Series] = {}
    ann_turnover: Dict[str, float] = {}
    cost_drag_ann_pct: Dict[str, float] = {}

    for sym in active_syms:
        spec = UNIVERSE[sym]
        df_sig = compute_instrument_signals_and_weights(bars_by_sym[sym], spec, cfg)

        # Half of round-trip bps per side applied to |delta_w|
        half_rt_dec = (spec.round_trip_cost_bps * 0.5 * cost_multiplier) / 10000.0
        gross_4h = df_sig["weight"] * df_sig["open_ret"]
        cost_4h = df_sig["delta_w"] * half_rt_dec
        net_4h = (gross_4h - cost_4h).dropna()

        d_net = net_4h.groupby(net_4h.index.floor("D")).sum()
        rets_cal[sym] = d_net.reindex(cal_idx).fillna(0.0)

        d_mkt = df_sig["open_ret"].dropna()
        mkt_cal[sym] = d_mkt.groupby(d_mkt.index.floor("D")).sum().reindex(cal_idx).fillna(0.0)

        d_lev = df_sig["weight"].abs().groupby(df_sig.index.floor("D")).mean()
        lev_cal[sym] = d_lev.reindex(cal_idx).ffill().fillna(0.0)

        net_sub = net_4h.loc[start_date:end_date]
        dw_sub = df_sig["delta_w"].loc[net_sub.index]
        cost_sub = cost_4h.loc[net_sub.index]
        yrs = max((net_sub.index[-1] - net_sub.index[0]).days / 365.25, 0.1)
        ann_turnover[sym] = float(dw_sub.sum() / yrs)
        cost_drag_ann_pct[sym] = float((cost_sub.sum() / yrs) * 100.0)

    df_d = pd.DataFrame(rets_cal, index=cal_idx)
    df_lev = pd.DataFrame(lev_cal, index=cal_idx)

    # Risk-parity aggregation across active asset classes (equal variance budget per class)
    ac_daily = {}
    ac_lev = {}
    for ac_name, cols in ASSET_CLASS_GROUPS.items():
        use = [c for c in cols if c in df_d.columns]
        if not use:
            continue
        inv_sqrt = 1.0 / np.sqrt(float(len(use)))
        ac_daily[ac_name] = df_d[use].sum(axis=1) * inv_sqrt
        ac_lev[ac_name] = df_lev[use].sum(axis=1) * inv_sqrt

    df_ac = pd.DataFrame(ac_daily, index=cal_idx)
    n_classes = float(len(df_ac.columns))
    inv_sqrt_ac = 1.0 / np.sqrt(max(n_classes, 1.0))

    raw_port = df_ac.sum(axis=1) * inv_sqrt_ac
    raw_lev = pd.DataFrame(ac_lev, index=cal_idx).sum(axis=1) * inv_sqrt_ac

    # Strictly causal 60-day EWMA portfolio volatility targeting (lagged 1 day)
    p_vol = (raw_port.ewm(span=60, min_periods=30).std() * np.sqrt(365.0)).shift(1).clip(lower=0.04)
    vol_scalar = (cfg.target_ann_vol / p_vol).fillna(1.0)
    port_ret = (raw_port * vol_scalar).clip(-0.08, 0.08)

    # Re-run scalar on unclipped vs actual equity
    equity = (1.0 + port_ret).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    gross_lev = raw_lev * vol_scalar

    return BacktestResult(
        port_returns=port_ret,
        raw_returns=raw_port,
        equity=equity,
        drawdown=drawdown,
        vol_scalar=vol_scalar,
        per_symbol_daily=df_d,
        market_daily=pd.DataFrame(mkt_cal, index=cal_idx),
        gross_leverage_daily=gross_lev,
        annual_turnover=ann_turnover,
        cost_drag_ann_pct=cost_drag_ann_pct,
    )


def compute_window_metrics(returns: pd.Series) -> Dict[str, float]:
    """Compute standardized 365-day calendar performance metrics for a slice."""
    r = returns.dropna()
    if len(r) < 10:
        return {}
    days = max((r.index[-1] - r.index[0]).days / 365.25, 1e-3)
    eq = (1.0 + r).cumprod()
    total_ret = float(eq.iloc[-1] - 1.0)
    cagr = float(eq.iloc[-1] ** (1.0 / days) - 1.0)
    ann_vol = float(r.std() * np.sqrt(365.0))
    sharpe = float((r.mean() / r.std()) * np.sqrt(365.0)) if r.std() > 0 else 0.0

    neg = r[r < 0]
    sortino = float((r.mean() / neg.std()) * np.sqrt(365.0)) if len(neg) > 5 and neg.std() > 0 else 0.0

    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    monthly = (1.0 + r).resample("ME").prod() - 1.0
    win_month_pct = float((monthly > 0).mean() * 100.0) if len(monthly) > 0 else 0.0

    return {
        "days": float((r.index[-1] - r.index[0]).days),
        "total_ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd_pct": max_dd * 100.0,
        "calmar": calmar,
        "win_month_pct": win_month_pct,
    }


def print_full_audit_report(data_dir: str) -> None:
    bars = load_4h_data(data_dir)
    cfg = StrategyConfig()

    res_0x = run_portfolio_backtest(bars, cfg, cost_multiplier=0.0)
    res_1x = run_portfolio_backtest(bars, cfg, cost_multiplier=1.0)
    res_2x = run_portfolio_backtest(bars, cfg, cost_multiplier=2.0)
    res_3x = run_portfolio_backtest(bars, cfg, cost_multiplier=3.0)
    res_delay = run_portfolio_backtest(bars, StrategyConfig(execution_delay_bars=2), cost_multiplier=1.0)

    windows = [
        ("IS  (2018-04 .. 2021-12)", "2018-04-01", "2021-12-31"),
        ("OOS (2022-01 .. 2026-12)", "2022-01-01", "2026-12-16"),
        ("IS-50%  (2018-04 .. 2022-06)", "2018-04-01", "2022-06-30"),
        ("OOS-50% (2022-07 .. 2026-12)", "2022-07-01", "2026-12-16"),
        ("FULL (2018-04 .. 2026-12)", "2018-04-01", "2026-12-16"),
    ]

    print("=" * 92)
    print("SYSTEMATIC CROSS-ASSET 4H VOLATILITY-TARGETED TREND — FULL AUDIT REPORT")
    print("=" * 92)
    print("Universe (8 instruments, 4 asset classes): EURUSD, USDJPY, XAUUSD, USOIL, NAS100, SPX500, BTCUSD, ETHUSD")
    print("Rule Set: EWMAC(48,192) + EWMAC(96,384) + Donchian(120), 20% Rebalance Buffer, 12% Vol Target")
    print(f"Avg Portfolio Gross Leverage (1x): {res_1x.gross_leverage_daily.mean():.2f}x\n")

    print("--- 1. IS / OOS & COST STRESS MATRIX ---")
    hdr = f"{'Window':29s} | {'Gross Sh':>8s} | {'1x Sh':>6s} {'1x CAGR':>8s} {'1x DD':>7s} | {'2x Sh':>6s} {'2x CAGR':>8s} {'2x DD':>7s} | {'3x Sh':>6s} | {'+4h Delay':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for label, s, e in windows:
        m0 = compute_window_metrics(res_0x.port_returns.loc[s:e])
        m1 = compute_window_metrics(res_1x.port_returns.loc[s:e])
        m2 = compute_window_metrics(res_2x.port_returns.loc[s:e])
        m3 = compute_window_metrics(res_3x.port_returns.loc[s:e])
        md = compute_window_metrics(res_delay.port_returns.loc[s:e])
        print(
            f"{label:29s} | {m0['sharpe']:8.2f} | {m1['sharpe']:6.2f} {m1['cagr_pct']:7.1f}% {m1['max_dd_pct']:6.1f}% | "
            f"{m2['sharpe']:6.2f} {m2['cagr_pct']:7.1f}% {m2['max_dd_pct']:6.1f}% | {m3['sharpe']:6.2f} | {md['sharpe']:9.2f}"
        )

    print("\n--- 2. PER-INSTRUMENT COST & STANDALONE SHARPE (POST-WARMUP) ---")
    for sym, spec in UNIVERSE.items():
        s1 = res_1x.per_symbol_daily[sym]
        s2 = res_2x.per_symbol_daily[sym]
        sh_is = compute_window_metrics(s1.loc["2018-04-01":"2021-12-31"])["sharpe"]
        sh_o1 = compute_window_metrics(s1.loc["2022-01-01":"2026-12-16"])["sharpe"]
        sh_o2 = compute_window_metrics(s2.loc["2022-01-01":"2026-12-16"])["sharpe"]
        print(
            f"  {sym:7s} ({spec.asset_class:11s}) | RT 1x={spec.round_trip_cost_bps:4.1f}bps | "
            f"Turn={res_1x.annual_turnover[sym]:4.1f}x/yr | IS Sh={sh_is:+.2f} | OOS 1x Sh={sh_o1:+.2f} | OOS 2x Sh={sh_o2:+.2f}"
        )

    print("\n--- 3. YEARLY PERFORMANCE (1x vs 2x COSTS) ---")
    for yr in range(2018, 2027):
        slc = res_1x.port_returns[res_1x.port_returns.index.year == yr]
        slc2 = res_2x.port_returns[res_2x.port_returns.index.year == yr]
        m1 = compute_window_metrics(slc)
        m2 = compute_window_metrics(slc2)
        print(
            f"  {yr}: 1x Ret={m1['total_ret_pct']:+6.1f}% Sh={m1['sharpe']:+.2f} DD={m1['max_dd_pct']:6.1f}% | "
            f"2x Ret={m2['total_ret_pct']:+6.1f}% Sh={m2['sharpe']:+.2f} DD={m2['max_dd_pct']:6.1f}%"
        )

    print("\n--- 4. CRISIS ALPHA / BENCHMARK CORRELATIONS ---")
    for bench in ["SPX500", "BTCUSD", "XAUUSD"]:
        c_full = res_1x.port_returns.corr(res_1x.market_daily[bench])
        c_oos = res_1x.port_returns.loc["2022-01-01":].corr(res_1x.market_daily[bench].loc["2022-01-01":])
        print(f"  Corr(Strategy, {bench:6s}): Full={c_full:+.3f} | OOS(22-26)={c_oos:+.3f}")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print_full_audit_report(os.path.join(root, "data_4h"))
