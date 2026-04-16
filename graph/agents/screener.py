import pytz
import yfinance as yf
from yfinance import EquityQuery
import pandas as pd
from datetime import datetime
from typing import Any
from .config import SCREENER_CONFIG
from .schema import *


def volume_scaler(volume: float) -> float:
    """
    Takes a daily volume and projects it into the expected volume by the current time of day.
    """
    et = pytz.timezone('US/Eastern')
    now = datetime.now(et)
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)

    if now < market_open:
        return 0.0
    elif now > market_close:
        return volume
    else:
        elapsed = (now - market_open).total_seconds()
        total = (market_close - market_open).total_seconds()
        return volume * (elapsed / total)


def build_swing_query() -> EquityQuery:
    """
    Builds the EquityQuery for our swing trading screen based on SCREENER_CONFIG.
    """

    # --- Tier 1: Universe quality ---
    price_floor     = EquityQuery("gt",   ["eodprice", SCREENER_CONFIG["price_min"]])
    price_ceiling   = EquityQuery("lt",   ["eodprice", SCREENER_CONFIG["price_max"]])
    volume_min      = EquityQuery("gt",   ["avgdailyvol3m", SCREENER_CONFIG["volume_min"]])
    mktcap_min      = EquityQuery("gte",  ["intradaymarketcap", SCREENER_CONFIG["market_cap_min"]])


    # Positive 52-week performance (relative strength proxy)
    rs_positive     = EquityQuery("gt",   ["fiftytwowkpercentchange", SCREENER_CONFIG["52wk_min_pct_change"]])

    # --- Tier 3: Volatility sweet spot ---
    # Beta 0.8–2.5: moves enough, not too wild
    beta_range      = EquityQuery("btwn", ["beta", SCREENER_CONFIG["beta_min"], SCREENER_CONFIG["beta_max"]])

    # --- Tier 4: Exchange & instrument type ---
    # NYSE = NYQ, NASDAQ = NMS in Yahoo's exchange codes
    us_exchanges    = EquityQuery("is-in",["exchange", "NYQ", "NMS"])

    # Combine everything with AND
    full_query = EquityQuery("and", [
        price_floor,
        price_ceiling,
        volume_min,
        mktcap_min,
        rs_positive,
        beta_range,
        us_exchanges,
    ])

    return full_query


def run_screen(size: int = 250) -> pd.DataFrame:
    """
    Runs the screen and returns a DataFrame of candidates.
    size max is 250 per Yahoo's limit.
    """
    query = build_swing_query()

    result = yf.screen(
        query,
        sortField="avgdailyvol3m",   # sort by volume — most liquid first
        sortAsc=False,
        size=size,
    )

    quotes = result.get("quotes", [])
    if not quotes:
        return pd.DataFrame()

    df = pd.DataFrame(quotes)
    return df


# ── Step 4: Local enrichment — compute derived fields ─────────────────────────
# The screener result gives you basic fields. We add computed columns
# that Yahoo doesn't return directly.

def enrich_candidates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    et = pytz.timezone('US/Eastern')
    now = datetime.now(et)
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    # ── Price vs MAs (already in screener result) ──────────────────────────
    df["above_50ma"]  = df["regularMarketPrice"] > df["fiftyDayAverage"]
    df["50ma_above_200ma"] = df["fiftyDayAverage"]    > df["twoHundredDayAverage"]

    # ── Volume ratio (only meaningful at EOD — see note above) ─────────────
    if now < market_open:
        # Pre-market: no intraday volume yet, skip vol_ratio filter entirely
        df["vol_ratio"] = None
        df["volume_surge"] = False
    else:
        scaled = volume_scaler(df["averageDailyVolume3Month"])
        df["vol_ratio"] = (df["regularMarketVolume"] / scaled).round(2)
        # print("Volume ratio for ", df["symbol"].tolist(), ": ", df["vol_ratio"].tolist())
        df["volume_surge"] = df["vol_ratio"] >= SCREENER_CONFIG["volume_surge_min"]
        
    total = len(df)
    print(f"Raw candidates:          {total}")
    print(f"Pass above_50ma:         {df['above_50ma'].sum()}")
    print(f"Pass 50ma_above_200ma:   {df['50ma_above_200ma'].sum()}")
    print(f"Pass volume_surge:       {df['volume_surge'].sum()}")
    print(f"Pass all three:          {(df['above_50ma'] & df['50ma_above_200ma'] & df['volume_surge']).sum()}")
    print()
    # show the stocks being cut and why
    # for _, row in df.iterrows():
    #     failed = []
    #     if not row["above_50ma"]:       failed.append("below 50ma")
    #     if not row["50ma_above_200ma"]: failed.append("50ma<200ma")
    #     if not row["volume_surge"]:     failed.append(f"vol_ratio={row['vol_ratio']:.2f}")
    #     if failed:
    #         print(f"  CUT {row['symbol']:<6}: {', '.join(failed)}")
    # # ──────────────────────────────────────────────────────────────────────


    # ── 52-week range position: 1.0 = at high, 0.0 = at low ───────────────
    week_range = df["fiftyTwoWeekHigh"] - df["fiftyTwoWeekLow"]
    df["range_position"] = (
        (df["regularMarketPrice"] - df["fiftyTwoWeekLow"]) / week_range
    ).round(4)

    # ── Distance from 52wk high (breakout proximity) ───────────────────────
    df["dist_from_52wk_high_pct"] = (
        df["fiftyTwoWeekHighChangePercent"].abs()  # already computed by Yahoo
    ).round(4)

    # ── Earnings proximity flag — don't swing into earnings ────────────────
    # now_ts = pd.Timestamp.utcnow().timestamp()
    # five_days = 5 * 86400
    # df["earnings_within_5d"] = (
    #     df["earningsTimestamp"]
    #     .apply(lambda x: 0 < (x - now_ts) < five_days if pd.notna(x) else False)
    # )


    print("Volume ratios: ", df[["symbol", "vol_ratio", ]].to_dict(orient="records"))
    print(len(df))
    # ── Apply MA filters now that we have the columns ──────────────────────
    df = df[df["above_50ma"] & df["50ma_above_200ma"] & df["volume_surge"]]
    print(len(df))
    return df.reset_index(drop=True)

SCREENER_OUTPUT_COLS = [
    "symbol",
    "vol_ratio",
    "regularMarketPrice",
    "averageDailyVolume3Month",
    "regularMarketVolume",
    "marketCap",
    "beta",
    "fiftyDayAverage",
    "twoHundredDayAverage",
    "fiftyTwoWeekHigh",
    "fiftyTwoWeekLow",
    "fiftyTwoWeekChangePercent",
    "dist_from_52wk_high_pct",
    "52wk_range_position",
    "composite_score",
    "sector",
    "industry",
    "exchange",
]


# ── Step 7: The LangGraph node function ───────────────────────────────────────

def screener_node(state: PipelineState) -> dict:
    """
    LangGraph node. Runs the full screener pipeline and
    writes results to state["watchlist"] and state["ticker_analyses"].
    """
    run_time = datetime.now(pytz.timezone('US/Eastern'))
    errors = []

    try:
        # Run screen
        raw = run_screen(size=250)

        # Enrich with derived fields
        enriched = enrich_candidates(raw)
        # enriched = raw[raw["symbol"] == "MRVL"].copy()  # TEMP — just test with Marvell

        # Rank and take top 25
        # ranked = rank_candidates(enriched, top_n=25)

        # Keep only columns we need
        available_cols = [c for c in SCREENER_OUTPUT_COLS if c in enriched.columns]
        final = enriched[available_cols].copy()

        # Build watchlist (ordered list of symbols)
        watchlist = final["symbol"].tolist()

        # Build ticker_analyses entries (one TickerAnalysis shell per ticker)
        ticker_analyses = {}
        for _, row in final.iterrows():
            symbol = row["symbol"]
            ticker_analyses[symbol] = {
                "ticker": symbol,
                    "screener_meta": {
                    "price":           row.get("regularMarketPrice"),
                    "volume":          row.get("regularMarketVolume"),
                    "avg_volume_3m":   row.get("averageDailyVolume3Month"),
                    "vol_ratio":       row.get("vol_ratio"),
                    "market_cap":      row.get("marketCap"),
                    "beta":            row.get("beta"),
                    "ema_50":          row.get("fiftyDayAverage"),
                    "ema_200":         row.get("twoHundredDayAverage"),
                    "week52_high":     row.get("fiftyTwoWeekHigh"),
                    "week52_low":      row.get("fiftyTwoWeekLow"),
                    "week52_chg_pct":  row.get("fiftyTwoWeekChangePercent"),
                    "dist_from_high":  row.get("dist_from_52wk_high_pct"),
                    "range_position":  row.get("52wk_range_position"),
                    "sector":          row.get("sector"),
                    "industry":        row.get("industry"),
                    "screened_at":     run_time.isoformat(),
                },
                "fundamental":       None,
                "sentiment":         None,
                "technical":         None,
                "risk":              None,
                "analysis_status":   "pending",
                "last_updated":      run_time.isoformat(),
            }

        return {
            "watchlist":       watchlist,
            "ticker_analyses": ticker_analyses,
            "errors":          state.get("errors", []) + errors,
        }

    except Exception as e:
        errors.append({
            "agent":     "screener",
            "ticker":    None,
            "error":     str(e),
            "timestamp": run_time.isoformat(),
        })
        return {
            "watchlist":       [],
            "ticker_analyses": {},
            "errors":          state.get("errors", []) + errors,
        }



if __name__ == "__main__":
    df = run_screen()
    enriched = enrich_candidates(df)
    cols = [c for c in SCREENER_OUTPUT_COLS if c in enriched.columns]
    df = enriched[cols].copy()
    print(df.head())
    print(df.columns)