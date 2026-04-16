import pytz
import yfinance as yf
from datetime import datetime, timezone
from .schema import FundamentalResult


def analyze_fundamentals(ticker: str) -> FundamentalResult:
    stock = yf.Ticker(ticker)
    info = stock.info
    
    # 1. Extract Key Metrics
    pe_ratio = info.get("trailingPE")
    forward_pe = info.get("forwardPE")
    debt_to_equity = info.get("debtToEquity") # Expressed as a percentage (e.g. 40.0)
    rev_growth = info.get("revenueGrowth")    # Decimal (e.g. 0.15 for 15%)
    profit_margins = info.get("profitMargins")
    
    # 2. Determine Quality Flag
    # Logic: High debt + negative margins = Fail. Strong growth + reasonable debt = Pass.
    quality = "pass"
    if debt_to_equity and debt_to_equity > 200: # High debt leverage
        quality = "flag"
    if profit_margins and profit_margins < 0:   # Company is losing money
        quality = "flag"
    if not rev_growth or rev_growth < 0:        # Shrinking revenue
        quality = "flag"
        
    # Hard fail if it's a "zombie company" (Negative margins + High debt)
    if (profit_margins and profit_margins < 0) and (debt_to_equity and debt_to_equity > 300):
        quality = "fail"

    # 3. Earnings Momentum
    momentum = "flat"
    if pe_ratio and forward_pe:
        if forward_pe < pe_ratio: 
            momentum = "accelerating" # Market expects higher earnings relative to price
        elif forward_pe > pe_ratio * 1.2:
            momentum = "decelerating"

    # 4. Valuation Stance
    stance = "fair"
    if pe_ratio:
        if pe_ratio > 50: stance = "stretched"
        elif pe_ratio < 15: stance = "cheap"

    # 5. Summary Generation (The LLM part)
    # You can pass these numbers to an LLM to write a 1-sentence summary
    summary_text = f"{ticker} shows {momentum} earnings momentum with a {stance} valuation."

    return FundamentalResult(
        quality_flag=quality,
        valuation_stance=stance,
        earnings_momentum=momentum,
        pe_ratio=pe_ratio,
        debt_to_equity=debt_to_equity,
        revenue_growth_qoq=rev_growth,
        catalyst_dates=[], # Can be populated via stock.calendar
        insider_activity="neutral", 
        short_interest_pct=info.get("shortPercentOfFloat"),
        summary=summary_text,
        analyzed_at=datetime.now(timezone.utc)
    )

def fundamental_node(state: dict) -> dict:
    """
    LangGraph node. Analyzes fundamentals for the ticker in state["current_ticker"].
    Writes results to state["ticker_analyses"][ticker]["fundamental"].
    """
    ticker_analyses = state.get("ticker_analyses", {})
    updated         = {}
    errors          = list(state.get("errors", []))
    run_time        = datetime.now(pytz.utc)

    for ticker, analysis in ticker_analyses.items():
        try:
            print(f"Running fundamental analysis for {ticker}...")
            result = analyze_fundamentals(ticker)
            updated[ticker] = analysis.copy()
            updated[ticker]["fundamental"] = result.model_dump()
        except Exception as e:
            error_msg = f"Fundamental analysis failed for {ticker}: {str(e)}"
            print(error_msg)
            errors.append(error_msg)

    return {
        "ticker_analyses": updated,
        "errors":          errors,
    } 