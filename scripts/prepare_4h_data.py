"""
Build lightweight 4H OHLCV datasets from 1-minute Dukascopy/exchange Parquet files.

Ensures every 4H bar is strictly aligned to UTC 4-hour boundaries and filters
thin holiday/Sunday micro-stubs (< 30 M1 bars) on non-24/7 TradFi markets.
"""
import os
import pandas as pd

M1_SOURCE_DIR = os.environ.get("M1_SOURCE_DIR", "./data_m1")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_4h")

SYMBOLS = [
    "EURUSD",
    "USDJPY",
    "XAUUSD",
    "USOIL",
    "NAS100",
    "SPX500",
    "BTCUSD",
    "ETHUSD",
]


def build_all(start_date: str = "2017-06-01") -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    total_bytes = 0
    for sym in SYMBOLS:
        src = os.path.join(M1_SOURCE_DIR, f"{sym}.parquet")
        df = pd.read_parquet(src, columns=["t", "o", "h", "l", "c", "v"])
        dt = pd.to_datetime(df["t"], unit="s", utc=True)
        df = df.loc[dt >= start_date].copy()
        df["b4"] = dt.loc[df.index].dt.floor("4h")
        bars = df.groupby("b4", sort=True).agg(
            o=("o", "first"),
            h=("h", "max"),
            l=("l", "min"),
            c=("c", "last"),
            v=("v", "sum"),
            m1_bars=("t", "count"),
        )
        if sym not in ("BTCUSD", "ETHUSD"):
            bars = bars[bars["m1_bars"] >= 30].copy()
        bars.index.name = "timestamp_utc"
        out_path = os.path.join(OUT_DIR, f"{sym}_4h.csv.gz")
        bars.to_csv(out_path, compression="gzip", float_format="%.8g")
        sz = os.path.getsize(out_path)
        total_bytes += sz
        print(f"{sym:7s}: {len(bars):6d} 4H bars ({bars.index[0]} -> {bars.index[-1]}) | {sz/1024:.1f} KB")
    print(f"Total compressed dataset size: {total_bytes / (1024*1024):.2f} MB")


if __name__ == "__main__":
    build_all()
