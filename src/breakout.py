# src/breakout.py
import pandas as pd
import datetime as dt

def find_unretested_breakouts_in_df(df, lookback=20, retest_tolerance_pct=0.5, min_age_days=30):
    """
    df: DataFrame with columns ['Open','High','Low','Close','Volume'] indexed by date.
    Returns list of dicts: [{'Date':..., 'Breakout_Level':..., 'Last_Close':...}, ...]
    """
    results = []
    if df is None or df.empty:
        return results

    df = df.copy()
    # ensure columns exist
    for c in ["High", "Low", "Close"]:
        if c not in df.columns:
            return results

    df.dropna(inplace=True)

    # resistance = previous lookback high (exclude current day)
    df["resistance"] = df["High"].shift(1).rolling(window=lookback).max()

    # breakout when close > resistance
    df["breakout"] = df["Close"] > df["resistance"]

    # cutoff date: at least min_age_days old (compare by date to avoid tz issues)
    cutoff_date = (dt.datetime.utcnow() - dt.timedelta(days=min_age_days)).date()

    for idx, row in df.loc[df["breakout"]].iterrows():
        breakout_date = idx.date()
        breakout_level = row["resistance"]

        if pd.isna(breakout_level):
            continue

        # only consider breakout >= min_age_days old
        if breakout_date > cutoff_date:
            continue

        # check if price retested breakout_level after breakout_date
        after_df = df.loc[idx:]
        tol = breakout_level * (retest_tolerance_pct / 100.0)
        lower, upper = breakout_level - tol, breakout_level + tol

        # retest if Low touched the zone at any point after breakout
        retested = ((after_df["Low"] <= upper) & (after_df["Low"] >= lower)).any()

        if not retested:
            results.append({
                "Date": idx.strftime("%Y-%m-%d"),
                "Breakout_Level": float(round(breakout_level, 2)),
                "Last_Close": float(round(df["Close"].iloc[-1], 2))
            })

    return results