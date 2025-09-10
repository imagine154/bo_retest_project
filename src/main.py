# src/main.py
import os
import logging
import boto3
import yfinance as yf
import pandas as pd
import datetime as dt
from breakout import find_unretested_breakouts_in_df
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Config via env vars
RUN_MODE = os.getenv("RUN_MODE", "LOCAL")  # LOCAL or AWS
LOCAL_CONFIG_PATH = os.getenv("LOCAL_CONFIG_PATH", "config/nifty500.txt")
CONFIG_S3_BUCKET = os.getenv("CONFIG_S3_BUCKET", "")   # set in Lambda env
CONFIG_S3_KEY = os.getenv("CONFIG_S3_KEY", "config/nifty500.txt")
RESULTS_S3_PREFIX = os.getenv("RESULTS_S3_PREFIX", "results/")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))  # chunk size for batch downloads

s3_client = boto3.client("s3", region_name=AWS_REGION) if RUN_MODE == "AWS" else None

def load_symbols():
    if RUN_MODE == "AWS":
        if not CONFIG_S3_BUCKET:
            raise ValueError("CONFIG_S3_BUCKET must be set in AWS mode")
        obj = s3_client.get_object(Bucket=CONFIG_S3_BUCKET, Key=CONFIG_S3_KEY)
        text = obj["Body"].read().decode("utf-8")
        lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
        return lines
    else:
        with open(LOCAL_CONFIG_PATH, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip() and not l.startswith("#")]
        return lines

def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def normalize_ticker_df(all_df, ticker):
    """
    yfinance.download can return a multiindex when multiple tickers are requested.
    This returns a tidy DataFrame per ticker.
    """
    if all_df is None or all_df.empty:
        return None
    # multiindex columns: (ticker, column)
    if isinstance(all_df.columns, pd.MultiIndex):
        try:
            df = all_df[ticker].copy()
        except Exception:
            return None
    else:
        # single ticker download returns columns directly
        df = all_df.copy()
    # ensure typical column names
    df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
    return df

def process_batch(batch, lookback=20, retest_tolerance_pct=0.5, min_age_days=30):
    results = []
    try:
        logger.info("Downloading batch of %d tickers", len(batch))
        # yfinance supports passing list; group_by='ticker' returns multiindex
        df = yf.download(tickers=batch, period="1y", group_by="ticker", auto_adjust=True, threads=True)
        # flatten if needed handled by normalize_ticker_df
    except Exception as e:
        logger.exception("Batch download failed: %s", e)
        return results

    for t in batch:
        try:
            tdf = normalize_ticker_df(df, t)
            out = find_unretested_breakouts_in_df(tdf, lookback=lookback,
                                                 retest_tolerance_pct=retest_tolerance_pct,
                                                 min_age_days=min_age_days)
            for o in out:
                o["Symbol"] = t
                results.append(o)
        except Exception as e:
            logger.exception("Failed for %s: %s", t, e)
            continue
    return results

def is_allowed_run_time_ist(include_1530=True):
    """Return True if current IST time is one of the desired 30-min slots from 09:15 to 15:15 (and optionally 15:30)."""
    now_utc = dt.datetime.utcnow()
    now_ist = now_utc + dt.timedelta(hours=5, minutes=30)
    # market days Mon-Fri
    if now_ist.weekday() >= 5:
        return False

    # baseline 09:15 IST today
    baseline = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    delta = now_ist - baseline
    if delta.total_seconds() < 0:
        return False

    # allow runs every 30 minutes starting from 09:15 up to 15:15
    # delta must be multiple of 1800 seconds and <= 6 hours (i.e., up to 15:15)
    if (delta.total_seconds() % 1800) == 0 and delta.total_seconds() <= 6 * 3600:
        return True

    # special-case include 15:30 if requested
    if include_1530 and now_ist.hour == 15 and now_ist.minute == 30:
        return True

    return False

def save_results(results):
    """Save to S3 (AWS) or local CSV."""
    if not results:
        logger.info("No results to save")
        return
    df = pd.DataFrame(results)
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    filename = f"unretested_breakouts_{ts}.csv"
    if RUN_MODE == "AWS":
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        key = RESULTS_S3_PREFIX.rstrip("/") + "/" + filename
        s3_client.put_object(Bucket=CONFIG_S3_BUCKET, Key=key, Body=csv_bytes)
        logger.info("Saved results to s3://%s/%s", CONFIG_S3_BUCKET, key)
    else:
        os.makedirs("results", exist_ok=True)
        local_path = os.path.join("results", filename)
        df.to_csv(local_path, index=False)
        logger.info("Saved results locally to %s", local_path)

def run_once():
    if not is_allowed_run_time_ist():
        logger.info("Not an allowed run time. Exiting.")
        return {"status": "skipped", "reason": "not_market_time"}

    symbols = load_symbols()
    logger.info("Loaded %d symbols", len(symbols))
    all_results = []
    for batch in chunk_list(symbols, BATCH_SIZE):
        res = process_batch(batch)
        all_results.extend(res)

    save_results(all_results)
    return {"status": "ok", "count": len(all_results)}

def lambda_handler(event, context):
    try:
        return run_once()
    except Exception as e:
        logger.exception("handler error: %s", e)
        raise

if __name__ == "__main__":
    # local run
    print(run_once())