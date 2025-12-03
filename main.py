# rolling_trend_test_fixed.py
import yfinance as yf
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

nifty_100_symbols = [
    "ADANIENT", "ADANIGREEN", "ADANIPORTS", "ATGL",
    "AMBUJACEM", "APOLLOHOSP", "ASIANPAINT", "AUBANK",
    "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV",
    "BANKBARODA", "BERGEPAINT", "BHARATFORG", "BHARTIARTL",
    "BIOCON", "BPCL", "BRITANNIA", "CHOLAFIN",
    "CIPLA", "COALINDIA", "COFORGE", "COLPAL",
    "DABUR", "DALBHARAT", "DIVISLAB", "DLF",
    "DRREDDY", "EICHERMOT", "GAIL",
    "GICRE", "GODREJCP", "GRASIM",
    "HAVELLS", "HCLTECH", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HAL", "HINDUNILVR",
    "ICICIBANK", "ICICIPRULI", "IDFCFIRSTB",
    "INDHOTEL", "INDIGO", "INDUSINDBK",
    "INFY", "IOC", "IRCTC", "ITC",
    "JINDALSTEL", "JSWSTEEL", "KOTAKBANK",
    "LT", "LTTS", "LICHSGFIN",
    "LTIM", "LODHA", "MARICO",
    "MARUTI", "MOTHERSON",
    "MUTHOOTFIN", "NAUKRI", "NESTLEIND",
    "NMDC", "NTPC", "ONGC", "PAGEIND",
    "PIDILITIND", "PIIND", "POLYCAB",
    "POWERGRID", "RELIANCE", "SAIL",
    "SBIN", "SHREECEM", "SIEMENS",
    "SUNPHARMA", "SBILIFE", "SRF",
    "TATACONSUM", "TATAMOTORS", "TATAPOWER",
    "TATASTEEL", "TCS", "TECHM", "TORNTPHARM",
    "TRENT", "TVSMOTOR", "ULTRACEMCO", "UPL",
    "VEDL", "VOLTAS", "WIPRO"
]

plt.rcParams["figure.figsize"] = (12, 6)

def fetch_returns(ticker, start="2025-01-01", end=None):
    """
    Fetch OHLCV from yfinance and compute percent returns on Close.
    Handles MultiIndex columns gracefully.
    """
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError("No data fetched for " + ticker)
    # if columns are MultiIndex, reduce to first level names (e.g. 'Open','High','Close',..)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.sort_index()
    df["return"] = df["Close"].pct_change() * 100  # percent returns
    df.dropna(inplace=True)
    return df

def rolling_trend_test(df, ticker, col="return", windows=[5,20], alpha=0.05):
    """
    Compute rolling mean and rolling t-test for windows.
    Returns per-window results dict and a list of directional decisions found for this ticker.
    Direction only recorded when H0 is rejected (p < alpha). Direction = sign(rolling mean).
    """
    results = {}
    directions = []  # list of (window, date, direction_str, roll_mean, roll_p)
    for w in windows:
        roll_mean = df[col].rolling(window=w).mean()
        roll_std = df[col].rolling(window=w).std(ddof=1)
        roll_n = df[col].rolling(window=w).count()  # will be = w when full
        roll_se = roll_std / np.sqrt(roll_n)

        roll_t = roll_mean / roll_se

        def t_to_p(t, n):
            if np.isnan(t) or n < 2:
                return np.nan
            dfree = int(n - 1)
            p = stats.t.sf(np.abs(t), dfree) * 2
            return p

        roll_p = [t_to_p(t, n) for t, n in zip(roll_t.fillna(np.nan), roll_n)]
        roll_p = pd.Series(roll_p, index=df.index)

        decision = roll_p < alpha

        res = pd.DataFrame({
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "roll_n": roll_n,
            "roll_se": roll_se,
            "roll_t": roll_t,
            "roll_p": roll_p,
            "reject_H0": decision
        })
        results[w] = res

        # --- choose last date where we actually have a full window (roll_n >= w)
        full_window_mask = res["roll_n"] >= w
        if full_window_mask.any():
            last_idx = res[full_window_mask].index[-1]
            last_full = res.loc[last_idx]
            if last_full["reject_H0"]:
                direction = "uptrend" if last_full["roll_mean"] > 0 else "downtrend"
                directions.append((
                    w,
                    last_idx.date(),
                    direction,
                    float(last_full["roll_mean"]),
                    float(last_full["roll_p"])
                ))
                # print per-window summary
                print(f"{ticker}: {w}-day window → REJECT H0 (p={last_full['roll_p']:.6f}), direction = {direction}")
                print(f"  date: {last_idx.date()}  mean={last_full['roll_mean']:.6f}%  t={last_full['roll_t']:.4f}  n={int(last_full['roll_n'])}")
        # else: no full window yet (not enough data)
    return results, directions

if __name__ == "__main__":
    uptrend_list = []
    downtrend_list = []
    failed = []

    for symbol in nifty_100_symbols:
        ticker_ns = f"{symbol}.NS"
        try:
            df = fetch_returns(ticker_ns, start="2025-01-01")
        except Exception as e:
            print(f"Skipping {symbol}: fetch error: {e}")
            failed.append(symbol)
            continue

        try:
            res_dict, directions = rolling_trend_test(df, ticker=symbol, col="return", windows=[5, 20], alpha=0.05)
            # If any window reports a direction, append to the appropriate list.
            # If multiple windows disagree, keep both entries (you can change behavior if you prefer voting).
            for w, date, direction, mean, p in directions:
                if direction == "uptrend":
                    uptrend_list.append((symbol, w, str(date), mean, p))
                else:
                    downtrend_list.append((symbol, w, str(date), mean, p))
        except Exception as e:
            print(f"Error processing {symbol}: {e}")
            failed.append(symbol)

    # Summary
    print("\n=== SUMMARY ===")
    print(f"Uptrend signals found: {len(uptrend_list)}")
    for s, w, date, mean, p in uptrend_list:
        print(f"  {s} | {w}-day | {date} | mean={mean:.6f}% | p={p:.6f}")

    print(f"\nDowntrend signals found: {len(downtrend_list)}")
    for s, w, date, mean, p in downtrend_list:
        print(f"  {s} | {w}-day | {date} | mean={mean:.6f}% | p={p:.6f}")

    if failed:
        print(f"\nTickers skipped/failed: {len(failed)}  (e.g. {failed[:5]})")
