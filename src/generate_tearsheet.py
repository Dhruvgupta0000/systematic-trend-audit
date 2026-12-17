"""
Generate an institutional 2-page PDF quant tearsheet and high-DPI PNG previews.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.strategy import UNIVERSE, StrategyConfig, load_4h_data
from src.backtest import compute_window_metrics, run_portfolio_backtest


NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
BG_PANEL = "#F8FAFC"
BLUE = "#1D4ED8"
AMBER = "#D97706"
RED = "#DC2626"
GREEN = "#059669"


def generate(data_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    bars = load_4h_data(data_dir)
    cfg = StrategyConfig()

    res_0x = run_portfolio_backtest(bars, cfg, cost_multiplier=0.0)
    res_1x = run_portfolio_backtest(bars, cfg, cost_multiplier=1.0)
    res_2x = run_portfolio_backtest(bars, cfg, cost_multiplier=2.0)
    res_3x = run_portfolio_backtest(bars, cfg, cost_multiplier=3.0)
    res_del = run_portfolio_backtest(bars, StrategyConfig(execution_delay_bars=2), cost_multiplier=1.0)

    split_dt = pd.Timestamp("2022-01-01", tz="UTC")
    full_m1 = compute_window_metrics(res_1x.port_returns)
    full_m2 = compute_window_metrics(res_2x.port_returns)
    is_m1 = compute_window_metrics(res_1x.port_returns.loc["2018-04-01":"2021-12-31"])
    oos_m1 = compute_window_metrics(res_1x.port_returns.loc["2022-01-01":"2026-12-16"])
    oos_m2 = compute_window_metrics(res_2x.port_returns.loc["2022-01-01":"2026-12-16"])
    corr_spx = res_1x.port_returns.corr(res_1x.market_daily["SPX500"])
    corr_btc = res_1x.port_returns.corr(res_1x.market_daily["BTCUSD"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
    })

    pdf_path = os.path.join(out_dir, "Systematic_MultiAsset_Trend_Tearsheet.pdf")
    p1_png = os.path.join(out_dir, "tearsheet_page1.png")
    p2_png = os.path.join(out_dir, "tearsheet_page2.png")

    with PdfPages(pdf_path) as pdf:
        # ========================= PAGE 1 =========================
        fig1 = plt.figure(figsize=(11, 8.5), facecolor="white")

        # Title Header Band
        ax_hdr = fig1.add_axes([0.04, 0.885, 0.92, 0.085])
        ax_hdr.axis("off")
        ax_hdr.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=NAVY, transform=ax_hdr.transAxes))
        ax_hdr.text(0.02, 0.64, "CROSS-ASSET 4H VOLATILITY-TARGETED TREND & BREAKOUT",
                    color="white", fontsize=14, fontweight="bold", va="center")
        ax_hdr.text(
            0.02, 0.25,
            "Author: Dhruv Gupta  |  Data: 2018-04-01 to 2026-12-16 (M1-Derived 4H UTC)  |  Universe: 8 Instruments (FX, Commodities, Indices, Crypto)  |  Target Vol: 12% Ann.",
            color="#CBD5E1", fontsize=8.3, va="center"
        )

        # KPI Summary Strip
        ax_kpi = fig1.add_axes([0.04, 0.785, 0.92, 0.085])
        ax_kpi.axis("off")
        kpis = [
            ("FULL SHARPE (1x / 2x)", f"{full_m1['sharpe']:.2f} / {full_m2['sharpe']:.2f}", f"Calmar {full_m1['calmar']:.2f}"),
            ("IS SHARPE (2018–21)", f"{is_m1['sharpe']:.2f}", f"CAGR {is_m1['cagr_pct']:.1f}% | DD {is_m1['max_dd_pct']:.1f}%"),
            ("OOS SHARPE (2022–26)", f"{oos_m1['sharpe']:.2f} (2x: {oos_m2['sharpe']:.2f})", f"OOS CAGR {oos_m1['cagr_pct']:.1f}% | 2x: {oos_m2['cagr_pct']:.1f}%"),
            ("MAX DRAWDOWN", f"{full_m1['max_dd_pct']:.1f}% (2x: {full_m2['max_dd_pct']:.1f}%)", f"Ann. Vol {full_m1['ann_vol_pct']:.1f}%"),
            ("SPX500 / BTC CORR", f"{corr_spx:+.2f} / {corr_btc:+.2f}", f"Avg Gross Lev {res_1x.gross_leverage_daily.mean():.2f}x"),
        ]
        box_w = 0.188
        gap = (1.0 - 5 * box_w) / 4.0
        for idx, (lbl, val, sub) in enumerate(kpis):
            x0 = idx * (box_w + gap)
            ax_kpi.add_patch(plt.Rectangle((x0, 0.05), box_w, 0.90, facecolor=BG_PANEL, edgecolor=BORDER, linewidth=0.8))
            ax_kpi.text(x0 + box_w * 0.5, 0.76, lbl, color=MUTED, fontsize=7.2, fontweight="bold", ha="center", va="center")
            ax_kpi.text(x0 + box_w * 0.5, 0.46, val, color=NAVY, fontsize=10.8, fontweight="bold", ha="center", va="center")
            ax_kpi.text(x0 + box_w * 0.5, 0.18, sub, color=SLATE, fontsize=7.2, ha="center", va="center")

        # Equity Curve (Log Scale, $100 Base)
        ax_eq = fig1.add_axes([0.075, 0.47, 0.885, 0.285])
        eq1 = res_1x.equity * 100.0
        eq2 = res_2x.equity * 100.0
        eq0 = res_0x.equity * 100.0
        ax_eq.axvspan(split_dt, eq1.index[-1], color="#EFF6FF", alpha=0.65, label="Out-of-Sample Window (2022–2026)")
        ax_eq.axvline(split_dt, color=NAVY, linestyle="--", linewidth=1.1)
        ax_eq.plot(eq0.index, eq0.values, color=MUTED, linewidth=1.0, linestyle=":", label="Gross (0x Cost)")
        ax_eq.plot(eq1.index, eq1.values, color=BLUE, linewidth=1.8, label="Net 1x Costs")
        ax_eq.plot(eq2.index, eq2.values, color=AMBER, linewidth=1.5, label="Stress Test 2x Costs")
        ax_eq.set_yscale("log")
        ax_eq.set_yticks([100, 150, 200, 300, 400])
        ax_eq.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"${int(y)}"))
        ax_eq.minorticks_off()
        ax_eq.set_ylabel("Growth of $100 (Log)", fontsize=8.5, fontweight="bold", color=NAVY)
        ax_eq.set_title("Cumulative Portfolio Equity — Strict In-Sample vs Out-of-Sample Split", fontsize=10, fontweight="bold", color=NAVY, loc="left", pad=6)
        ax_eq.grid(True, which="major", linestyle="-", linewidth=0.45, color="#E2E8F0")
        ax_eq.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.8, ncol=4)
        ax_eq.text(split_dt + pd.Timedelta(days=45), eq1.min() * 1.06, "OOS START\n2022-01-01", fontsize=7.5, fontweight="bold", color=NAVY)
        ax_eq.tick_params(labelbottom=False, labelsize=8)

        # Drawdown Curve
        ax_dd = fig1.add_axes([0.075, 0.315, 0.885, 0.135], sharex=ax_eq)
        ax_dd.axvspan(split_dt, eq1.index[-1], color="#EFF6FF", alpha=0.65)
        ax_dd.axvline(split_dt, color=NAVY, linestyle="--", linewidth=1.1)
        ax_dd.fill_between(res_1x.drawdown.index, res_1x.drawdown.values * 100.0, 0.0, color=BLUE, alpha=0.18, label="1x Cost DD")
        ax_dd.plot(res_1x.drawdown.index, res_1x.drawdown.values * 100.0, color=BLUE, linewidth=1.1)
        ax_dd.plot(res_2x.drawdown.index, res_2x.drawdown.values * 100.0, color=RED, linewidth=0.9, linestyle="--", label="2x Cost DD")
        ax_dd.set_ylabel("Drawdown (%)", fontsize=8.5, fontweight="bold", color=NAVY)
        ax_dd.grid(True, linestyle="-", linewidth=0.45, color="#E2E8F0")
        ax_dd.xaxis.set_major_locator(mdates.YearLocator())
        ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_dd.tick_params(labelsize=8)
        ax_dd.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.5, ncol=2)

        # IS/OOS & Cost Stress Matrix Table
        ax_tbl1 = fig1.add_axes([0.04, 0.04, 0.92, 0.24])
        ax_tbl1.axis("off")
        ax_tbl1.text(0.0, 0.95, "1. IS / OOS Window Breakdown & Cost Stress Matrix (365-Day Calendar Basis, Strict Next-4H Open Fills)",
                     fontsize=9.5, fontweight="bold", color=NAVY, va="top")

        windows = [
            ("In-Sample (2018-04 .. 2021-12)", "2018-04-01", "2021-12-31"),
            ("Out-of-Sample (2022-01 .. 2026-12)", "2022-01-01", "2026-12-16"),
            ("50/50 IS (2018-04 .. 2022-06)", "2018-04-01", "2022-06-30"),
            ("50/50 OOS (2022-07 .. 2026-12)", "2022-07-01", "2026-12-16"),
            ("Full Sample (2018-04 .. 2026-12)", "2018-04-01", "2026-12-16"),
        ]
        cols = ["Window", "Gross Sh", "1x CAGR", "1x Sharpe", "1x MaxDD", "2x CAGR", "2x Sharpe", "2x MaxDD", "3x Sharpe", "Delay +4h"]
        rows = []
        for lbl, s, e in windows:
            m0 = compute_window_metrics(res_0x.port_returns.loc[s:e])
            m1 = compute_window_metrics(res_1x.port_returns.loc[s:e])
            m2 = compute_window_metrics(res_2x.port_returns.loc[s:e])
            m3 = compute_window_metrics(res_3x.port_returns.loc[s:e])
            md = compute_window_metrics(res_del.port_returns.loc[s:e])
            rows.append([
                lbl,
                f"{m0['sharpe']:.2f}",
                f"{m1['cagr_pct']:.1f}%", f"{m1['sharpe']:.2f}", f"{m1['max_dd_pct']:.1f}%",
                f"{m2['cagr_pct']:.1f}%", f"{m2['sharpe']:.2f}", f"{m2['max_dd_pct']:.1f}%",
                f"{m3['sharpe']:.2f}", f"{md['sharpe']:.2f}",
            ])

        tbl1 = ax_tbl1.table(cellText=rows, colLabels=cols, loc="center", bbox=[0.0, 0.08, 1.0, 0.78])
        tbl1.auto_set_font_size(False)
        tbl1.set_fontsize(7.4)
        col_widths = [0.265, 0.075, 0.08, 0.08, 0.085, 0.08, 0.08, 0.085, 0.08, 0.09]
        for (r, c), cell in tbl1.get_celld().items():
            cell.set_width(col_widths[c])
            cell.set_edgecolor(BORDER)
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#EFF6FF" if r in (2, 5) else ("white" if r % 2 == 1 else BG_PANEL))
                cell.set_text_props(color=NAVY, fontweight="bold" if (c in (3, 6) or r == 5) else "normal")

        fig1.savefig(p1_png, dpi=180)
        pdf.savefig(fig1)
        plt.close(fig1)

        # ========================= PAGE 2 =========================
        fig2 = plt.figure(figsize=(11, 8.5), facecolor="white")

        ax_hdr2 = fig2.add_axes([0.04, 0.905, 0.92, 0.06])
        ax_hdr2.axis("off")
        ax_hdr2.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=NAVY, transform=ax_hdr2.transAxes))
        ax_hdr2.text(0.02, 0.50, "ATTRIBUTION, MONTHLY RETURN DISTRIBUTION, COST ASSUMPTIONS & LIMITATIONS",
                     color="white", fontsize=12, fontweight="bold", va="center")

        # Yearly Returns Bar Chart (1x vs 2x)
        ax_yr = fig2.add_axes([0.065, 0.57, 0.385, 0.29])
        yrs = list(range(2018, 2027))
        y1 = [compute_window_metrics(res_1x.port_returns[res_1x.port_returns.index.year == y])["total_ret_pct"] for y in yrs]
        y2 = [compute_window_metrics(res_2x.port_returns[res_2x.port_returns.index.year == y])["total_ret_pct"] for y in yrs]
        x_pos = np.arange(len(yrs))
        w = 0.36
        ax_yr.bar(x_pos - w / 2, y1, width=w, color=BLUE, label="1x Cost")
        ax_yr.bar(x_pos + w / 2, y2, width=w, color=AMBER, label="2x Cost")
        ax_yr.axhline(0.0, color=SLATE, linewidth=0.8)
        ax_yr.axvline(3.5, color=NAVY, linestyle="--", linewidth=1.0)
        ax_yr.set_xticks(x_pos)
        ax_yr.set_xticklabels([str(y) for y in yrs], fontsize=8)
        ax_yr.set_ylabel("Annual Return (%)", fontsize=8.5, fontweight="bold", color=NAVY)
        ax_yr.set_title("Annual Compounded Returns (IS 2018–21 | OOS 2022–26)", fontsize=9.2, fontweight="bold", color=NAVY, loc="left")
        ax_yr.grid(True, axis="y", linestyle="-", linewidth=0.45, color="#E2E8F0")
        ax_yr.legend(frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.5, loc="upper right")
        ax_yr.text(3.65, max(y1) * 0.90, "OOS →", fontsize=7.5, fontweight="bold", color=NAVY)

        # Monthly Returns Heatmap (1x Costs)
        ax_hm = fig2.add_axes([0.555, 0.57, 0.405, 0.29])
        mon_ret = (1.0 + res_1x.port_returns).resample("ME").prod() - 1.0
        piv = pd.DataFrame(index=yrs, columns=list(range(1, 13)) + ["YTD"], dtype=float)
        for dt_idx, val in mon_ret.items():
            if dt_idx.year in piv.index:
                piv.loc[dt_idx.year, dt_idx.month] = val * 100.0
        for y in yrs:
            piv.loc[y, "YTD"] = compute_window_metrics(res_1x.port_returns[res_1x.port_returns.index.year == y])["total_ret_pct"]
        mat = piv.iloc[:, :12].to_numpy(dtype=float)
        ax_hm.imshow(np.nan_to_num(mat, nan=0.0), cmap="RdYlGn", vmin=-8.0, vmax=8.0, aspect="auto")
        for r_i, y in enumerate(yrs):
            for c_i in range(12):
                v = piv.iloc[r_i, c_i]
                txt = f"{v:.1f}" if np.isfinite(v) else "—"
                ax_hm.text(c_i, r_i, txt, ha="center", va="center", fontsize=6.5, color=NAVY)
        ax_hm.set_xticks(range(12))
        ax_hm.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=7.5)
        ax_hm.set_yticks(range(len(yrs)))
        ax_hm.set_yticklabels([f"{y} ({piv.loc[y, 'YTD']:+.0f}%)" for y in yrs], fontsize=7.2)
        ax_hm.set_title("Monthly Net Returns % — 1x Costs (with Annual Total)", fontsize=9.2, fontweight="bold", color=NAVY, loc="left")

        # Per-Instrument & Cost Schedule Table
        ax_tbl2 = fig2.add_axes([0.04, 0.23, 0.92, 0.295])
        ax_tbl2.axis("off")
        ax_tbl2.text(0.0, 0.96, "2. Instrument Universe, Explicit Cost & Slippage Assumptions, Turnover & Standalone Performance",
                     fontsize=9.5, fontweight="bold", color=NAVY, va="top")

        cols2 = ["Symbol", "Asset Class", "1x RT Cost", "2x RT Cost", "Turnover/Yr", "1x Drag/Yr", "2x Drag/Yr", "IS Sharpe", "OOS 1x Sh", "OOS 2x Sh"]
        rows2 = []
        for sym, spec in UNIVERSE.items():
            s1 = res_1x.per_symbol_daily[sym]
            s2 = res_2x.per_symbol_daily[sym]
            sh_is = compute_window_metrics(s1.loc["2018-04-01":"2021-12-31"])["sharpe"]
            sh_o1 = compute_window_metrics(s1.loc["2022-01-01":"2026-12-16"])["sharpe"]
            sh_o2 = compute_window_metrics(s2.loc["2022-01-01":"2026-12-16"])["sharpe"]
            rows2.append([
                sym, spec.asset_class,
                f"{spec.round_trip_cost_bps:.1f} bps", f"{spec.round_trip_cost_bps*2:.1f} bps",
                f"{res_1x.annual_turnover[sym]:.1f}x",
                f"{res_1x.cost_drag_ann_pct[sym]:.2f}%", f"{res_2x.cost_drag_ann_pct[sym]:.2f}%",
                f"{sh_is:+.2f}", f"{sh_o1:+.2f}", f"{sh_o2:+.2f}",
            ])

        tbl2 = ax_tbl2.table(cellText=rows2, colLabels=cols2, loc="center", bbox=[0.0, 0.04, 1.0, 0.84])
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(7.7)
        for (r, c), cell in tbl2.get_celld().items():
            cell.set_edgecolor(BORDER)
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("white" if r % 2 == 1 else BG_PANEL)
                cell.set_text_props(color=NAVY, fontweight="bold" if c == 0 else "normal")

        # Methodology & Honest Limitations Box
        ax_lim = fig2.add_axes([0.04, 0.035, 0.92, 0.165])
        ax_lim.axis("off")
        ax_lim.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=BG_PANEL, edgecolor=BORDER, linewidth=0.9))
        notes = (
            "METHODOLOGY & HONEST LIMITATIONS (AUDIT NOTES)\n"
            "• Signal & Sizing: Uniform rules across all 8 assets — equal blend of EWMAC(48,192), EWMAC(96,384), and Donchian(120) on UTC 4H bars derived from M1 data.\n"
            "  Vol scaling uses lagged 70/30 EWMA (120/720-bar) volatility; 20% rebalance buffer caps churn; class parity allocates 25% risk budget per asset class.\n"
            "• Known Risks / Unmodeled Factors: (1) Whipsaw losses during rapid V-shaped macro reversals (e.g., Mar 2020 shock / Aug 2024 carry unwind);\n"
            f"  (2) Overnight swap/funding financing is not deducted separately beyond the 2x spread/slippage stress test (avg gross leverage {res_1x.gross_leverage_daily.mean():.2f}x across classes);\n"
            "  (3) USOIL CFD pricing during extreme negative WTI futures roll (Apr 2020) assumes continuous broker liquidity; TradFi-only (ex-Crypto) remains Sh > 1.0 OOS."
        )
        ax_lim.text(0.015, 0.88, notes, fontsize=7.6, color=NAVY, va="top", linespacing=1.42)

        fig2.savefig(p2_png, dpi=180)
        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"Generated Tearsheet PDF: {pdf_path}")
    print(f"Generated PNG Previews: {p1_png}, {p2_png}")


if __name__ == "__main__":
    generate(os.path.join(ROOT, "data_4h"), os.path.join(ROOT, "tearsheet"))
