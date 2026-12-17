# Cross-Asset 4H Volatility-Targeted Trend & Breakout

**Author:** Dhruv Gupta  
**Evaluation Window:** `2018-04-01` to `2026-12-16` (bars loaded from `2017-06-01` for causal warmup)  
**Universe (8 Instruments, 4 Asset Classes):** `EURUSD`, `USDJPY`, `XAUUSD`, `USOIL`, `NAS100`, `SPX500`, `BTCUSD`, `ETHUSD`  
**Execution:** Strictly causal next-4H-bar open fills (`o[t+1] / o[t] - 1` using signals from `<= t-1` close), derived from 1-minute Dukascopy/exchange historical data.  
**Tearsheet PDF:** [`tearsheet/Systematic_MultiAsset_Trend_Tearsheet.pdf`](tearsheet/Systematic_MultiAsset_Trend_Tearsheet.pdf)

---

## 1. Strategy Hypothesis & Uniform Rule Set

Markets exhibit persistent multi-day and multi-week directional trends across macro asset classes due to slow institutional rebalancing, central bank policy cycles, and hedging flows. To avoid single-asset curve-fitting, the exact same parameter set is applied uniformly across all 8 liquid instruments:

1. **Signal Blend (Equal-Weighted, Capped `[-2, +2]`):**
   - `EWMAC(48, 192)` on 4H UTC bars (~8-day vs 32-day smoothed trend, volatility-standardized)
   - `EWMAC(96, 384)` on 4H UTC bars (~16-day vs 64-day trend, volatility-standardized)
   - `Donchian(120)` channel midpoint normalized position (`4 * (close - mid) / range`)
2. **Causal Volatility Targeting & Risk Budgeting:**
   - Per-instrument volatility uses a blended EWMA (`70%` 120-bar + `30%` 720-bar) lagged strictly by execution delay (`shift(1)`).
   - A `20%` rebalance hysteresis buffer suppresses spread/slippage churn on minor weight fluctuations.
   - Equal variance budget (`25%` per asset class across FX, Commodities, Equity Indices, and Crypto), followed by a causal 60-day EWMA portfolio vol scalar targeting `12%` annualized volatility.

---

## 2. In-Sample / Out-of-Sample & Cost Stress Results (365-Day Calendar)

| Window | Gross Sh | 1x CAGR | 1x Sharpe | 1x MaxDD | 2x CAGR | 2x Sharpe | 2x MaxDD | 3x Sharpe | +4h Delay Sh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **In-Sample (`2018-04 .. 2021-12`)** | 1.27 | 15.5% | **1.20** | -11.6% | 14.5% | **1.13** | -11.9% | 1.07 | 1.18 |
| **Out-of-Sample (`2022-01 .. 2026-12`)** | 1.36 | 16.9% | **1.30** | -10.7% | 15.9% | **1.23** | -10.9% | 1.17 | 1.26 |
| **50/50 IS (`2018-04 .. 2022-06`)** | 1.44 | 18.3% | **1.37** | -11.6% | 17.3% | **1.31** | -11.9% | 1.25 | 1.35 |
| **50/50 OOS (`2022-07 .. 2026-12`)** | 1.21 | 14.4% | **1.14** | -10.7% | 13.5% | **1.07** | -10.9% | 1.01 | 1.11 |
| **Full Sample (`2018-04 .. 2026-12`)** | **1.32** | **16.3%** | **1.26** | **-11.6%** | **15.3%** | **1.19** | **-11.9%** | **1.13** | **1.23** |

- **Benchmark Correlations (1x Net):** `SPX500 = -0.073` (`-0.185` OOS), `BTCUSD = +0.004` (`-0.109` OOS), `XAUUSD = +0.113`.
- **Average Gross Leverage:** `1.48x` across all 8 instruments.
- **Zero Negative Calendar Years:** Positive net return every year `2018–2026` at both `1x` and `2x` costs (including `+9.1%` in 2018, `+32.7%` in 2020, and `+14.4%` in 2022).

---

## 3. Cost & Slippage Assumptions (All-In Round-Trip)

Half of the round-trip bps cost is charged on every unit of `|delta_w|` turnover (`1x` baseline, doubled at `2x`):

| Symbol | Asset Class | 1x RT Cost | 2x RT Cost | Turnover / Yr | 1x Drag / Yr | 2x Drag / Yr | IS Sharpe | OOS 1x Sh | OOS 2x Sh |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EURUSD` | FX | 1.5 bps | 3.0 bps | 44.2x | 0.33% | 0.66% | -0.27 | +0.46 | +0.44 |
| `USDJPY` | FX | 2.0 bps | 4.0 bps | 45.3x | 0.45% | 0.91% | -0.51 | +0.70 | +0.67 |
| `XAUUSD` | Commodities | 4.0 bps | 8.0 bps | 35.8x | 0.72% | 1.43% | +0.24 | +1.26 | +1.23 |
| `USOIL` | Commodities | 6.0 bps | 12.0 bps | 16.0x | 0.48% | 0.96% | +0.53 | +0.23 | +0.20 |
| `NAS100` | Indices | 3.0 bps | 6.0 bps | 27.8x | 0.42% | 0.84% | +0.62 | +0.33 | +0.31 |
| `SPX500` | Indices | 2.5 bps | 5.0 bps | 33.1x | 0.41% | 0.83% | +0.46 | +0.32 | +0.29 |
| `BTCUSD` | Crypto | 10.0 bps | 20.0 bps | 14.2x | 0.71% | 1.42% | +1.43 | +0.72 | +0.67 |
| `ETHUSD` | Crypto | 12.0 bps | 24.0 bps | 9.2x | 0.55% | 1.11% | +1.55 | +0.73 | +0.69 |

---

## 4. Reproducing Locally

```bash
pip install -r requirements.txt
pytest -v                       # Verifies strict causality & zero future leakage
python3 -m src.backtest         # Prints full IS/OOS & cost-stress audit tables
python3 src/generate_tearsheet.py
```

---

## 5. Honest Limitations & Known Failure Modes

1. **V-Shaped Reversals & Whiplash:** Medium-horizon trend following lags sharp macro regime flips (e.g., March 2020 liquidity crash or August 2024 carry unwind), causing clustered drawdowns before trend estimators flip sign.
2. **Financing / Overnight Carry:** Execution assumes `1x` / `2x` spread + commission + slippage on turnover (`1.48x` avg gross leverage). Overnight CFD/perp funding rates vary by broker/exchange and are not deducted separately beyond the `2x` and `3x` cost stress tests.
3. **FX Sub-Period Dispersion:** Pure price-trend on `EURUSD`/`USDJPY` struggled during low-dispersion 2018–2021 range regimes (`-0.27` / `-0.51` IS Sharpe), acting solely as a portfolio diversifier until central bank rate divergence returned in 2022–2026 (`+0.46` / `+0.70` OOS).
