"""Download split/dividend-adjusted daily OHLCV for NIFTY 50 equities into
the exact long-format CSV expected by finflow_dit.data.preprocessing.
"""

import argparse
import os
import time
import pandas as pd
import yfinance as yf

# NIFTY 50 universe grouped into 8 integer sector_ids (0..7)
NIFTY50_SECTORS = {
    # 0: Financial Services
    "HDFCBANK.NS": 0, "ICICIBANK.NS": 0, "SBIN.NS": 0, "AXISBANK.NS": 0,
    "KOTAKBANK.NS": 0, "BAJFINANCE.NS": 0, "BSE.NS": 0, "SHRIRAMFIN.NS": 0,
    "BAJAJFINSV.NS": 0, "SBILIFE.NS": 0, "JIOFIN.NS": 0, "HDFCLIFE.NS": 0,
    # 1: IT & Telecom
    "INFY.NS": 1, "TCS.NS": 1, "HCLTECH.NS": 1, "TECHM.NS": 1, "BHARTIARTL.NS": 1,
    # 2: Oil, Gas & Power
    "RELIANCE.NS": 2, "COALINDIA.NS": 2, "ONGC.NS": 2, "NTPC.NS": 2, "POWERGRID.NS": 2,
    # 3: Automobiles
    "M&M.NS": 3, "MARUTI.NS": 3, "BAJAJ-AUTO.NS": 3, "EICHERMOT.NS": 3, "TMPV.NS": 3,
    # 4: FMCG & Consumer
    "ITC.NS": 4, "HINDUNILVR.NS": 4, "NESTLEIND.NS": 4, "TATACONSUM.NS": 4,
    "TITAN.NS": 4, "ASIANPAINT.NS": 4, "TRENT.NS": 4, "ETERNAL.NS": 4,
    # 5: Healthcare
    "SUNPHARMA.NS": 5, "APOLLOHOSP.NS": 5, "DRREDDY.NS": 5, "CIPLA.NS": 5, "MAXHEALTH.NS": 5,
    # 6: Metals & Mining
    "TATASTEEL.NS": 6, "HINDALCO.NS": 6, "JSWSTEEL.NS": 6, "ADANIENT.NS": 6,
    # 7: Industrials, Construction & Services
    "LT.NS": 7, "ULTRACEMCO.NS": 7, "GRASIM.NS": 7, "BEL.NS": 7,
    "ADANIPORTS.NS": 7, "INDIGO.NS": 7,
}


def download_universe(
    sectors: dict,
    start: str,
    end: str,
    out: str,
    min_days: int = 0,
    pause_sec: float = 0.15,
) -> pd.DataFrame:
    """Download adjusted daily OHLCV for `sectors` (ticker -> sector_id) into the long CSV
    format. `end` is exclusive (yfinance semantics). Returns the written frame."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    frames, skipped = [], []
    for ticker, sec_id in sectors.items():
        try:
            df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=True,
                             multi_level_index=False, progress=False)
            if df is None or df.empty:
                skipped.append((ticker, "empty"))
                continue
            df = df.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low",
                                                  "Close": "close", "Volume": "volume"})
            df = df[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
            df = df[df["close"] > 0.0]
            if len(df) < min_days:
                skipped.append((ticker, f"only {len(df)} rows (< {min_days})"))
                continue
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["ticker"] = ticker
            df["sector_id"] = sec_id
            frames.append(df[["date", "ticker", "sector_id", "open", "high", "low", "close", "volume"]])
            print(f"Downloaded {ticker:<15s} | rows={len(df):4d} | {df['date'].min()} -> {df['date'].max()}")
        except Exception as exc:  # network / symbol errors are reported, not fatal
            skipped.append((ticker, str(exc)))
        time.sleep(pause_sec)  # gentle pacing to avoid Yahoo rate limits
    if not frames:
        raise RuntimeError("No tickers downloaded successfully.")
    full_df = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
    full_df.to_csv(out, index=False)
    print(f"\nSaved {out}: {len(full_df):,} rows, {full_df['ticker'].nunique()} tickers, "
          f"{full_df['date'].nunique()} trading days.")
    if skipped:
        print("Skipped tickers:", skipped)
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=str, default="2014-01-01")
    parser.add_argument("--end", type=str, default="2026-11-27")
    parser.add_argument("--out", type=str, default="data/nifty50_daily.csv")
    parser.add_argument("--min-days", type=int, default=500, help="Skip tickers with fewer valid trading days")
    args = parser.parse_args()
    download_universe(NIFTY50_SECTORS, args.start, args.end, args.out, min_days=args.min_days)


if __name__ == "__main__":
    main()
