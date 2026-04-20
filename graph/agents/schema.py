from __future__ import annotations
from datetime import datetime
from typing import Annotated, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field

from langgraph.graph.message import add_messages


# ── Sub-models written by the Screener ──────────────────────────────────────

class ScreenerMeta(BaseModel):
    price: float
    volume: int
    avg_volume_20d: int
    atr_pct: float
    rs_rating: float          # 0–100, relative strength vs market
    sector: str
    market_cap: float
    ema_50: float
    ema_200: float
    earnings_date: datetime | None
    screened_at: datetime


# ── Sub-models written by analysis agents ────────────────────────────────────

class FundamentalResult(BaseModel):
    quality_flag: Literal["pass", "flag", "fail"]
    valuation_stance: Literal["cheap", "fair", "stretched"]
    earnings_momentum: Literal["accelerating", "flat", "decelerating"]
    pe_ratio: float | None
    debt_to_equity: float | None
    revenue_growth_qoq: float | None
    catalyst_dates: list[datetime]
    insider_activity: Literal["buying", "selling", "neutral"]
    short_interest_pct: float | None
    summary: str              # LLM-generated for filing interpretation
    analyzed_at: datetime


class SentimentResult(BaseModel):
    score: float              # -1.0 (very bearish) to 1.0 (very bullish)
    direction: Literal["bullish", "bearish", "neutral"]
    catalyst_flags: list[str] # e.g. ["FDA_date", "earnings_beat_rumor"]
    news_summary: str         # LLM-generated
    sources_scanned: int
    analyzed_at: datetime


class TechnicalResult(BaseModel):
    signal_strength: float    # -1.0 to 1.0
    setup_type: str           # e.g. "bull_flag", "breakout", "pullback_to_ema"
    trend_direction: Literal["up", "down", "sideways"]
    key_levels: dict[str, float]  # {"support": 142.5, "resistance": 151.0}
    indicators: dict[str, float]  # {"rsi": 58.2, "macd_hist": 0.34, ...}
    volume_confirmation: bool
    analyzed_at: datetime


class RiskResult(BaseModel):
    verdict: Literal["approved", "vetoed"]
    veto_reason: str | None
    position_size_shares: int
    position_size_usd: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    portfolio_risk_pct: float  # % of total equity being risked
    analyzed_at: datetime


# ── Per-ticker container ─────────────────────────────────────────────────────

class TickerAnalysis(BaseModel):
    ticker: str
    screener_score: float
    screener_meta: ScreenerMeta
    fundamental: FundamentalResult | None = None
    sentiment: SentimentResult | None = None
    technical: TechnicalResult | None = None
    risk: RiskResult | None = None
    analysis_status: Literal["pending", "partial", "complete", "vetoed"] = "pending"
    last_updated: datetime = Field(default_factory=datetime.utcnow)

    def is_analysis_complete(self) -> bool:
        return all([self.fundamental, self.sentiment, self.technical, self.risk])

    def get_signal_scores(self) -> dict[str, float | None]:
        return {
            "fundamental": self.fundamental.score if self.fundamental else None,
            "sentiment":   self.sentiment.score   if self.sentiment   else None,
            "technical":   self.technical.score   if self.technical   else None,
        }


def _quality_to_score(f: FundamentalResult | None) -> float | None:
    if not f:
        return None
    mapping = {"pass": 1.0, "flag": 0.5, "fail": 0.0}
    return mapping[f.quality_flag]


# ── Portfolio models ─────────────────────────────────────────────────────────

class Position(BaseModel):
    ticker: str
    shares: int
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    entry_date: datetime
    unrealized_pnl: float
    unrealized_pnl_pct: float


class PortfolioState(BaseModel):
    cash_available: float
    total_equity: float
    open_positions: dict[str, Position] = {}
    sector_exposure: dict[str, float] = {}  # sector -> % of portfolio
    # User-configurable risk parameters
    max_position_pct: float = 0.10   # 10% max per position
    max_sector_pct: float = 0.30     # 30% max per sector
    daily_loss_limit: float = 0.02   # halt if down 2% on the day
    last_synced: datetime = Field(default_factory=datetime.utcnow)


# ── Decision model ───────────────────────────────────────────────────────────

class TradeDecision(BaseModel):
    ticker: str
    action: Literal["enter_long", "enter_short", "watch", "pass"]
    confidence: float          # 0.0–1.0
    reasoning: str
    signal_breakdown: dict[str, float]  # {"technical": 0.8, "sentiment": 0.6, ...}
    approval_status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AgentError(BaseModel):
    agent: str
    ticker: str | None
    error: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Top-level LangGraph state ────────────────────────────────────────────────



class PipelineState(TypedDict):
    runtime_start: datetime
    mode: Literal["screen", "analyze", "monitor"]

    # Core data — agents read and write into these
    watchlist: list[str]                        # ordered ticker symbols
    ticker_analyses: dict[str, TickerAnalysis]  # the main per-ticker store
    portfolio: PortfolioState | None

    # Outputs
    decisions: list[TradeDecision]
    errors: list[AgentError]

    # LangGraph message history (required for LLM agents)
    messages: Annotated[list, add_messages]
    
class SignalScores(BaseModel):
    # These match your 'signal_scores' dictionary
    technical: float
    sentiment: float
    fundamental: float

class TradeDecision(BaseModel):
    rank: int | None
    ticker: str
    decision: Literal["strong_buy", "buy", "watch", "sell", "pass"]
    confidence: float
    
    # Optional fields for when decision is 'watch' or 'pass'
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    position_size_usd: Optional[float] = None
    hold_days_est: Optional[int] = None
    
    primary_signal: str
    signal_scores: SignalScores
    
    note: str
    risks: str
    watchlist_reason: Optional[str] = None

# This is the top-level container for your list
class FinalTradeList(BaseModel):
    recommendations: List[TradeDecision]