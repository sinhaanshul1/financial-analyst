from datetime import datetime
import pytz
from .schema import *
def build_decision_prompt(state: dict) -> str:
    """
    Builds the prompt sent to the LLM Decision Agent.
    Receives full pipeline state, formats all agent outputs
    per ticker into a structured prompt for the LLM to reason over.
    """
    portfolio   = state.get("portfolio", {})
    analyses    = state.get("ticker_analyses", {})
    run_time    = datetime.now(pytz.timezone("America/New_York")).strftime("%Y-%m-%d %H:%M ET")

    # ── Portfolio context ─────────────────────────────────────────────────
    cash            = portfolio.get("cash_available", 0)
    total_equity    = portfolio.get("total_equity", 0)
    open_positions  = portfolio.get("open_positions", {})
    sector_exposure = portfolio.get("sector_exposure", {})

    open_pos_text = "None" if not open_positions else "\n".join(
        f"  - {ticker}: {pos.get('shares')} shares @ ${pos.get('entry_price'):.2f}, "
        f"P&L: {pos.get('unrealized_pnl_pct', 0)*100:.1f}%"
        for ticker, pos in open_positions.items()
    )

    sector_text = "None" if not sector_exposure else "\n".join(
        f"  - {sector}: {pct*100:.1f}%"
        for sector, pct in sector_exposure.items()
    )

    # ── Per-ticker analysis blocks ─────────────────────────────────────────
    ticker_blocks = []

    for ticker, analysis in analyses.items():
        print("FOUND THIS TICKER IN ANALYSES:", ticker)
        meta        = analysis.get("screener_meta", {})
        fundamental = analysis.get("fundamental") or {}
        sentiment   = analysis.get("sentiment") or {}
        technical   = analysis.get("technical") or {}
        risk        = analysis.get("risk") or {}

        # Skip if risk agent vetoed — Decision agent never overrides risk
        # if risk.get("verdict") == "vetoed":
        #     continue

        # Skip if analysis is incomplete
        # status = analysis.get("analysis_status", "pending")
        # if status not in ("complete", "partial"):
        #     continue

        # ── Format each agent's output concisely ─────────────────────────
        screener_section = f"""
  Screener:
    Price:          ${meta.get('price', 'N/A')}
    Market cap:     ${meta.get('market_cap', 0)/1e9:.1f}B
    Beta:           {meta.get('beta', 'N/A')}
    Vol ratio:      {meta.get('vol_ratio', 'N/A')}x avg volume
    52wk position:  {meta.get('range_position', 'N/A')} (0=low, 1=high)
    Sector:         {meta.get('sector', 'N/A')}
    Industry:       {meta.get('industry', 'N/A')}"""

        fundamental_section = f"""
  Fundamental:
    Score:          {fundamental.get('score', 'N/A')} (-1 bearish → +1 bullish)
    Confidence:     {fundamental.get('confidence', 'N/A')}
    Quality flag:   {fundamental.get('quality_flag', 'N/A')}
    Valuation:      {fundamental.get('valuation_stance', 'N/A')}
    Earnings trend: {fundamental.get('earnings_momentum', 'N/A')}
    P/E ratio:      {fundamental.get('pe_ratio', 'N/A')}
    Revenue growth: {fundamental.get('revenue_growth_qoq', 'N/A')}
    Insider activity: {fundamental.get('insider_activity', 'N/A')}
    Short interest: {fundamental.get('short_interest_pct', 'N/A')}%
    Upcoming catalysts: {', '.join(str(d) for d in fundamental.get('catalyst_dates', [])) or 'None'}""" \
        if fundamental else "  Fundamental: Not analyzed"

        sentiment_section = f"""
  Sentiment & News:
    Score:          {sentiment.get('score', 'N/A')} (-1 bearish → +1 bullish)
    Confidence:     {sentiment.get('confidence', 'N/A')}
    Direction:      {sentiment.get('direction', 'N/A')}
    Catalyst flags: {', '.join(sentiment.get('catalyst_flags', [])) or 'None'}
    Sources:        {sentiment.get('sources_scanned', 0)} articles scanned
    Summary:        {sentiment.get('news_summary', 'No summary available')}""" \
        if sentiment else "  Sentiment: Not analyzed"

        technical_section = f"""
  Technical:
    Score:          {technical.get('score', 'N/A')} (-1 bearish → +1 bullish)
    Confidence:     {technical.get('confidence', 'N/A')}
    Setup type:     {technical.get('setup_type', 'N/A')}
    Trend:          {technical.get('trend_direction', 'N/A')}
    RSI:            {technical.get('indicators', {}).get('rsi', 'N/A')}
    MACD histogram: {technical.get('indicators', {}).get('macd_hist', 'N/A')}
    Volume confirm: {technical.get('volume_confirmation', 'N/A')}
    Key levels:     support=${technical.get('key_levels', {}).get('support', 'N/A')}, resistance=${technical.get('key_levels', {}).get('resistance', 'N/A')}""" \
        if technical else "  Technical: Not analyzed"

#         risk_section = f"""
#   Risk:
#     Verdict:        {risk.get('verdict', 'N/A')}
#     Position size:  {risk.get('position_size_shares', 'N/A')} shares (${risk.get('position_size_usd', 0):.0f})
#     Stop loss:      ${risk.get('stop_loss', 'N/A')}
#     Take profit:    ${risk.get('take_profit', 'N/A')}
#     Risk/reward:    {risk.get('risk_reward_ratio', 'N/A')}:1
#     Portfolio risk: {risk.get('portfolio_risk_pct', 0)*100:.1f}% of equity""" \
#         if risk else "  Risk: Not analyzed"

        ticker_blocks.append(f"""
--- {ticker} ---{screener_section}{fundamental_section}{sentiment_section}{technical_section}
""")

    all_tickers = "\n".join(ticker_blocks) if ticker_blocks else "No tickers passed all filters."
    prompt = f"""You are a professional swing trader and portfolio manager making trade decisions.
Today is {run_time}. Trading mode: SWING.

═══════════════════════════════════════════
PORTFOLIO CONTEXT
═══════════════════════════════════════════
Cash available:    ${cash:,.0f}
Total equity:      ${total_equity:,.0f}
Cash as % equity:  {(cash/total_equity*100) if total_equity else 0:.1f}%

Open positions:
{open_pos_text}

Current sector exposure:
{sector_text}

═══════════════════════════════════════════
CANDIDATE ANALYSIS
═══════════════════════════════════════════
Each ticker has been analyzed by four agents:
- Screener:    liquidity, trend structure, momentum
- Fundamental: company health, valuation, earnings quality
- Sentiment:   recent news, catalysts, market narrative
- Technical:   price action, indicators, key levels
- Risk:        position sizing, stop placement (already approved by risk agent)

Scores use a unified scale: -1.0 (strongly bearish) to +1.0 (strongly bullish).
The Risk agent has already vetoed any position that violates risk rules.
Do NOT override risk verdicts.

{all_tickers}

═══════════════════════════════════════════
DECISION INSTRUCTIONS
═══════════════════════════════════════════
For each ticker above, make a trading decision for a SWING trading approach.

Consider:
1. Signal confluence — do technical, sentiment, and fundamental all agree?
2. Portfolio fit — does adding this position increase sector concentration risk?
3. Timing — is this a good entry point or has the move already happened?
4. Risk/reward — is the setup worth the capital allocation?
5. Cash preservation — do not deploy all cash at once, keep 20-30% reserve

Decision options:
- "strong_buy":  High conviction, all signals aligned, enter full position size
- "buy":         Good setup, most signals aligned, enter with standard size
- "watch":       Promising but timing is off or signals are mixed — add to watchlist, re-evaluate next session
- "do_not_buy":  Signals are weak, conflicting, or risk outweighs reward

Return your response as a JSON array only — no preamble, no explanation outside the JSON.
Sort by rank (1 = highest conviction).
"""
    return prompt


