import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
from datetime import datetime, timezone
from .schema import TechnicalResult, AgentError
# Assume TechnicalResult is imported from your schema

def generate_technical_signals(ticker: str) -> TechnicalResult:
    """
    Downloads 6 months of daily data, calculates indicators, 
    and returns a strictly typed TechnicalResult.
    """
    # 1. Fetch historical data
    df = yf.download(ticker, period="6mo", interval="1d", progress=False)
    
    if df.empty or len(df) < 50:
        raise ValueError(f"Not enough data to analyze {ticker}")

    # Flatten multi-index columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
         df.columns = df.columns.get_level_values(0)

    # 2. Calculate Indicators using pandas-ta
    df.ta.ema(length=20, append=True)
    df.ta.ema(length=50, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    # MACD columns usually generate as: MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9

    # Extract the most recent row for current signals
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    # Map dynamic column names (pandas-ta appends params to names)
    ema20 = latest.get("EMA_20")
    ema50 = latest.get("EMA_50")
    rsi = latest.get("RSI_14")
    macd_hist = latest.get("MACDh_12_26_9") # The histogram
    prev_macd_hist = prev.get("MACDh_12_26_9")

    # 3. Determine Trend Direction
    if ema20 > ema50 and latest["Close"] > ema20:
        trend = "up"
    elif ema20 < ema50 and latest["Close"] < ema20:
        trend = "down"
    else:
        trend = "sideways"

    # 4. Calculate Key Levels (20-day local highs and lows)
    recent_20 = df.tail(20)
    support = recent_20["Low"].min()
    resistance = recent_20["High"].max()

    # 5. Volume Confirmation (Is today's volume higher than 20-day avg?)
    avg_vol = recent_20["Volume"].mean()
    vol_confirmation = latest["Volume"] > avg_vol and latest["Close"] > latest["Open"]

    # 6. Setup Type & Signal Strength (-1.0 to 1.0)
    setup = "none"
    signal = 0.0

    # Basic Swing Trading Logic
    if trend == "up":
        if rsi < 40:
            setup = "pullback_oversold"
            signal = 0.6
        elif latest["Close"] > resistance * 0.99: # Within 1% of breakout
            setup = "breakout_watch"
            signal = 0.8 if vol_confirmation else 0.4
    
    # MACD momentum shift
    if macd_hist > 0 and prev_macd_hist <= 0:
        setup = "macd_crossover"
        signal += 0.3 # Boost signal

    # Cap signal between -1.0 and 1.0
    signal = max(-1.0, min(1.0, signal))

    # 7. Construct and return the Pydantic model
    return TechnicalResult(
        signal_strength=round(signal, 2),
        setup_type=setup,
        trend_direction=trend,
        key_levels={"support": round(float(support), 2), "resistance": round(float(resistance), 2)},
        indicators={
            "rsi": round(float(rsi), 2),
            "macd_hist": round(float(macd_hist), 4),
            "ema_20": round(float(ema20), 2),
            "ema_50": round(float(ema50), 2)
        },
        volume_confirmation=bool(vol_confirmation),
        analyzed_at=datetime.now(timezone.utc)
    )

# --- LangGraph Node Wrapper ---
def technical_node(state: dict) -> dict:
    """
    Iterates through the watchlist in state, runs technical analysis,
    and updates the ticker_analyses dictionary.
    """
    
    ticker_analyses = state.get("ticker_analyses", {})
    watchlist = state.get("watchlist", ['MRVL'])
    watchlist = ['MRVL'] if not watchlist else watchlist
    errors = state.get("errors", [])
    print('Running technical analysis node... with watchlist:', watchlist)
    for ticker in watchlist:
        try:
            # Generate the Pydantic model
            print('Analyzing ticker:', ticker)
            tech_result = generate_technical_signals(ticker)
            print(tech_result)
            # Update the state dict
            if ticker in ticker_analyses:
                ticker_analyses[ticker]["technical"] = tech_result.model_dump()
                # You can also update the analysis_status here if you wish
                
        except Exception as e:
            errors.append(AgentError(
                agent="technical",
                ticker=ticker,
                error=str(e)
            ))

    return {"ticker_analyses": ticker_analyses, "errors": errors}