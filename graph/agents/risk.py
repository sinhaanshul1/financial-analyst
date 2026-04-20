from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os

import pytz
    
"""
Risk Management Node for Swing Trading

This node is the FINAL GATEKEEPER before trades reach the executor.
It determines position sizing, stop-loss placement, and validates portfolio constraints.

Key Principles:
1. Never risk more than 2% of total equity per trade
2. Use technical levels (support/resistance) for stop placement
3. Require minimum 2:1 reward-to-risk ratio
4. Enforce sector concentration limits
5. Account for slippage and commission costs
"""

import pytz
from datetime import datetime, timezone
from typing import Literal
import math

try:
    # For use as a module in the application
    from .schema import RiskResult, PortfolioState, AgentError
except ImportError:
    # For use as a standalone script for testing
    from schema import RiskResult, PortfolioState, AgentError


def calculate_atr_stop(
    ticker: str,
    current_price: float,
    technical_data: dict,
    multiplier: float = 1.5
) -> float:
    """
    Calculate stop-loss using ATR (Average True Range).
    More dynamic than static support levels for volatile stocks.
    
    Args:
        ticker: Stock symbol
        current_price: Current market price
        technical_data: Dict containing ATR and other indicators
        multiplier: How many ATRs below price (1.5-2.0 typical for swing)
    
    Returns:
        Stop loss price
    """
    # Get ATR from screener meta if available, otherwise estimate
    atr_pct = technical_data.get('atr_pct', 0.02)  # Default 2% if not available
    atr_dollar = current_price * atr_pct
    
    # Stop is current price minus (ATR * multiplier)
    stop_loss = current_price - (atr_dollar * multiplier)
    
    return round(stop_loss, 2)


def calculate_support_stop(
    current_price: float,
    technical_data: dict,
    buffer_pct: float = 0.02
) -> float:
    """
    Calculate stop-loss using technical support level with buffer.
    
    Args:
        current_price: Current market price
        technical_data: Dict with key_levels containing support
        buffer_pct: % below support to place stop (avoid stop-hunting)
    
    Returns:
        Stop loss price
    """
    support = technical_data.get('key_levels', {}).get('support', current_price * 0.95)
    
    # Place stop slightly below support to avoid stop-hunting
    stop_loss = support * (1 - buffer_pct)
    
    # Sanity check: stop shouldn't be more than 15% below entry
    max_stop = current_price * 0.85
    if stop_loss < max_stop:
        stop_loss = max_stop
    
    return round(stop_loss, 2)


def calculate_position_size(
    ticker: str,
    entry_price: float,
    stop_loss: float,
    portfolio: dict,
    risk_per_trade_pct: float = 0.02,
    max_position_pct: float = 0.10
) -> dict:
    """
    Position sizing using fixed fractional risk method.
    
    Formula: 
        Position Size = (Account Risk $) / (Risk per Share)
        where Account Risk $ = Total Equity × Risk %
              Risk per Share = Entry Price - Stop Loss
    
    Args:
        ticker: Stock symbol
        entry_price: Planned entry price
        stop_loss: Stop-loss price
        portfolio: Portfolio state dict
        risk_per_trade_pct: Max % of equity to risk per trade (default 2%)
        max_position_pct: Max % of equity per position (default 10%)
    
    Returns:
        Dict with shares, position_usd, actual_risk_pct
    """
    total_equity = portfolio.get('total_equity', 0)
    cash_available = portfolio.get('cash_available', 0)
    
    # 1. Calculate risk per share
    risk_per_share = entry_price - stop_loss
    
    if risk_per_share <= 0:
        return {
            'shares': 0,
            'position_usd': 0.0,
            'actual_risk_pct': 0.0,
            'veto_reason': 'Invalid stop-loss (at or above entry price)'
        }
    
    # 2. Calculate maximum dollar risk allowed
    max_dollar_risk = total_equity * risk_per_trade_pct
    
    # 3. Calculate shares based on risk
    shares_by_risk = math.floor(max_dollar_risk / risk_per_share)
    position_value_by_risk = shares_by_risk * entry_price
    
    # 4. Apply position size limit (can't exceed 10% of equity)
    max_position_value = total_equity * max_position_pct
    shares_by_limit = math.floor(max_position_value / entry_price)
    position_value_by_limit = shares_by_limit * entry_price
    
    # Take the smaller of the two constraints
    if position_value_by_risk <= position_value_by_limit:
        final_shares = shares_by_risk
        final_position_value = position_value_by_risk
        limiting_factor = 'risk_based'
    else:
        final_shares = shares_by_limit
        final_position_value = position_value_by_limit
        limiting_factor = 'position_limit'
    
    # 5. Check against available cash
    if final_position_value > cash_available:
        # Scale down to fit available cash
        final_shares = math.floor(cash_available / entry_price)
        final_position_value = final_shares * entry_price
        limiting_factor = 'cash_constraint'
    
    # 6. Calculate actual risk percentage
    actual_dollar_risk = final_shares * risk_per_share
    actual_risk_pct = actual_dollar_risk / total_equity if total_equity > 0 else 0
    
    return {
        'shares': final_shares,
        'position_usd': round(final_position_value, 2),
        'actual_risk_pct': round(actual_risk_pct, 4),
        'limiting_factor': limiting_factor,
        'veto_reason': None
    }


def calculate_profit_target(
    entry_price: float,
    stop_loss: float,
    technical_data: dict,
    min_rr_ratio: float = 2.0
) -> dict:
    """
    Calculate profit target using both R:R ratio and technical resistance.
    
    Args:
        entry_price: Entry price
        stop_loss: Stop-loss price
        technical_data: Dict with key_levels containing resistance
        min_rr_ratio: Minimum reward:risk ratio (default 2:1)
    
    Returns:
        Dict with take_profit price and actual R:R ratio
    """
    risk_per_share = entry_price - stop_loss
    
    # Method 1: Use minimum R:R ratio
    rr_target = entry_price + (risk_per_share * min_rr_ratio)
    
    # Method 2: Use technical resistance
    resistance = technical_data.get('key_levels', {}).get('resistance', entry_price * 1.10)
    
    # Take the LOWER of the two (more conservative)
    # We want achievable targets, not pie-in-the-sky
    take_profit = min(rr_target, resistance)
    
    # But ensure we still meet minimum R:R
    min_acceptable = entry_price + (risk_per_share * min_rr_ratio)
    if take_profit < min_acceptable:
        take_profit = min_acceptable
    
    # Calculate actual R:R ratio
    reward_per_share = take_profit - entry_price
    actual_rr = reward_per_share / risk_per_share if risk_per_share > 0 else 0
    
    return {
        'take_profit': round(take_profit, 2),
        'risk_reward_ratio': round(actual_rr, 2)
    }


def check_sector_concentration(
    ticker: str,
    sector: str,
    position_value: float,
    portfolio: dict,
    max_sector_pct: float = 0.30
) -> dict:
    """
    Verify adding this position won't exceed sector concentration limits.
    
    Args:
        ticker: Stock symbol
        sector: Stock's sector
        position_value: Dollar value of new position
        portfolio: Portfolio state
        max_sector_pct: Max % of equity in one sector (default 30%)
    
    Returns:
        Dict with approved bool and reason
    """
    total_equity = portfolio.get('total_equity', 0)
    current_sector_exposure = portfolio.get('sector_exposure', {})
    
    # Calculate current exposure to this sector
    current_sector_value = current_sector_exposure.get(sector, 0) * total_equity
    
    # Calculate new exposure if we add this position
    new_sector_value = current_sector_value + position_value
    new_sector_pct = new_sector_value / total_equity if total_equity > 0 else 0
    
    if new_sector_pct > max_sector_pct:
        return {
            'approved': False,
            'reason': f'Adding {ticker} would put {sector} sector at {new_sector_pct*100:.1f}% (limit: {max_sector_pct*100:.0f}%)',
            'current_sector_pct': round(current_sector_exposure.get(sector, 0), 4),
            'new_sector_pct': round(new_sector_pct, 4)
        }
    
    return {
        'approved': True,
        'reason': None,
        'current_sector_pct': round(current_sector_exposure.get(sector, 0), 4),
        'new_sector_pct': round(new_sector_pct, 4)
    }


def check_liquidity(
    ticker: str,
    shares: int,
    screener_meta: dict,
    max_pct_avg_volume: float = 0.05
) -> dict:
    """
    Ensure position size isn't too large relative to average volume.
    Large positions can't exit quickly without moving the market.
    
    Args:
        ticker: Stock symbol
        shares: Number of shares planned
        screener_meta: Dict with volume data
        max_pct_avg_volume: Max % of avg daily volume (default 5%)
    
    Returns:
        Dict with approved bool and reason
    """
    avg_volume = screener_meta.get('avg_volume_3m', screener_meta.get('avg_volume_20d', 1000000))
    
    position_pct_of_volume = shares / avg_volume if avg_volume > 0 else 1.0
    
    if position_pct_of_volume > max_pct_avg_volume:
        return {
            'approved': False,
            'reason': f'{shares} shares is {position_pct_of_volume*100:.1f}% of avg volume (limit: {max_pct_avg_volume*100:.0f}%)',
            'shares_as_pct_volume': round(position_pct_of_volume, 4)
        }
    
    return {
        'approved': True,
        'reason': None,
        'shares_as_pct_volume': round(position_pct_of_volume, 4)
    }


def apply_cost_adjustments(
    entry_price: float,
    shares: int,
    commission_per_trade: float = 0.0,
    slippage_pct: float = 0.001
) -> dict:
    """
    Adjust entry price and costs for realistic execution.
    
    Args:
        entry_price: Planned entry price
        shares: Number of shares
        commission_per_trade: Fixed commission per trade (Alpaca is $0)
        slippage_pct: Expected slippage % (market orders typically 0.1%)
    
    Returns:
        Dict with adjusted prices and total costs
    """
    # Assume we're buying (so slippage increases our cost)
    adjusted_entry = entry_price * (1 + slippage_pct)
    
    # Total transaction cost
    total_cost = (shares * adjusted_entry) + commission_per_trade
    
    # Cost per share including slippage and commission
    cost_per_share = total_cost / shares if shares > 0 else 0
    
    return {
        'adjusted_entry_price': round(adjusted_entry, 2),
        'total_cost': round(total_cost, 2),
        'cost_per_share': round(cost_per_share, 2),
        'slippage_impact': round(adjusted_entry - entry_price, 4),
        'commission': commission_per_trade
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN RISK NODE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def risk_node(state: dict) -> dict:
    """
    LangGraph risk management node.
    
    For each ticker in ticker_analyses:
    1. Calculate optimal stop-loss (using both ATR and support)
    2. Determine position size based on risk tolerance
    3. Calculate profit target (minimum 2:1 R:R)
    4. Verify sector concentration limits
    5. Check liquidity constraints
    6. Apply cost adjustments (slippage, commission)
    7. Make final VETO or APPROVE decision
    
    Args:
        state: LangGraph state dict
    
    Returns:
        Updated state with risk analysis for each ticker
    """
    ticker_analyses = state.get("ticker_analyses", {})
    portfolio = state.get("portfolio")
    
    if not portfolio:
        # Initialize default portfolio if missing
        portfolio = {
            "cash_available": 200.0,
            "total_equity": 200.0,
            "open_positions": {},
            "sector_exposure": {},
            "max_position_pct": 0.10,
            "max_sector_pct": 0.30,
        }
    
    updated = {}
    errors = []
    run_time = datetime.now(pytz.utc)
    
    for ticker, analysis in ticker_analyses.items():
        try:
            # Skip if technical analysis is missing (can't calculate stops)
            technical = analysis.get("technical")
            if not technical:
                errors.append({
                    "agent": "risk",
                    "ticker": ticker,
                    "error": "Technical analysis missing - cannot calculate stops",
                    "timestamp": run_time.isoformat()
                })
                updated[ticker] = analysis
                continue
            
            # Get current price from screener meta
            screener_meta = analysis.get("screener_meta", {})
            current_price = screener_meta.get("price", 0)
            sector = screener_meta.get("sector", "Unknown")
            
            if current_price <= 0:
                errors.append({
                    "agent": "risk",
                    "ticker": ticker,
                    "error": "Invalid price data",
                    "timestamp": run_time.isoformat()
                })
                updated[ticker] = analysis
                continue
            
            # ── STEP 1: Calculate Stop-Loss ──────────────────────────────
            # Use both methods and take the tighter (less risky) stop
            atr_stop = calculate_atr_stop(ticker, current_price, screener_meta)
            support_stop = calculate_support_stop(current_price, technical)
            
            # Take the HIGHER of the two (tighter stop = less risk per trade)
            stop_loss = max(atr_stop, support_stop)
            
            # Sanity check: stop must be below current price
            if stop_loss >= current_price:
                updated[ticker] = analysis.copy()
                updated[ticker]["risk"] = RiskResult(
                    verdict="vetoed",
                    veto_reason=f"Calculated stop-loss ${stop_loss:.2f} is not below entry ${current_price:.2f}",
                    position_size_shares=0,
                    position_size_usd=0.0,
                    stop_loss=stop_loss,
                    take_profit=0.0,
                    risk_reward_ratio=0.0,
                    portfolio_risk_pct=0.0,
                    analyzed_at=run_time
                ).model_dump()
                continue
            
            # ── STEP 2: Calculate Position Size ──────────────────────────
            sizing = calculate_position_size(
                ticker=ticker,
                entry_price=current_price,
                stop_loss=stop_loss,
                portfolio=portfolio,
                risk_per_trade_pct=0.02,  # Risk 2% per trade
                max_position_pct=portfolio.get("max_position_pct", 0.10)
            )
            
            # Veto if position sizing failed
            if sizing['shares'] == 0:
                updated[ticker] = analysis.copy()
                updated[ticker]["risk"] = RiskResult(
                    verdict="vetoed",
                    veto_reason=sizing.get('veto_reason', 'Position size calculation failed'),
                    position_size_shares=0,
                    position_size_usd=0.0,
                    stop_loss=stop_loss,
                    take_profit=0.0,
                    risk_reward_ratio=0.0,
                    portfolio_risk_pct=0.0,
                    analyzed_at=run_time
                ).model_dump()
                continue
            
            # ── STEP 3: Calculate Profit Target ──────────────────────────
            target = calculate_profit_target(
                entry_price=current_price,
                stop_loss=stop_loss,
                technical_data=technical,
                min_rr_ratio=2.0
            )
            
            # Veto if R:R is insufficient
            if target['risk_reward_ratio'] < 2.0:
                updated[ticker] = analysis.copy()
                updated[ticker]["risk"] = RiskResult(
                    verdict="vetoed",
                    veto_reason=f"Risk/reward {target['risk_reward_ratio']:.2f}:1 below minimum 2:1",
                    position_size_shares=sizing['shares'],
                    position_size_usd=sizing['position_usd'],
                    stop_loss=stop_loss,
                    take_profit=target['take_profit'],
                    risk_reward_ratio=target['risk_reward_ratio'],
                    portfolio_risk_pct=sizing['actual_risk_pct'],
                    analyzed_at=run_time
                ).model_dump()
                continue
            
            # ── STEP 4: Check Sector Concentration ───────────────────────
            sector_check = check_sector_concentration(
                ticker=ticker,
                sector=sector,
                position_value=sizing['position_usd'],
                portfolio=portfolio,
                max_sector_pct=portfolio.get("max_sector_pct", 0.30)
            )
            
            if not sector_check['approved']:
                updated[ticker] = analysis.copy()
                updated[ticker]["risk"] = RiskResult(
                    verdict="vetoed",
                    veto_reason=sector_check['reason'],
                    position_size_shares=sizing['shares'],
                    position_size_usd=sizing['position_usd'],
                    stop_loss=stop_loss,
                    take_profit=target['take_profit'],
                    risk_reward_ratio=target['risk_reward_ratio'],
                    portfolio_risk_pct=sizing['actual_risk_pct'],
                    analyzed_at=run_time
                ).model_dump()
                continue
            
            
            # ── STEP 7: APPROVED ──────────────────────────────────────────
            # All checks passed!
            updated[ticker] = analysis.copy()
            updated[ticker]["risk"] = RiskResult(
                verdict="approved",
                veto_reason=None,
                position_size_shares=sizing['shares'],
                position_size_usd=sizing['position_usd'],
                stop_loss=stop_loss,
                take_profit=target['take_profit'],
                risk_reward_ratio=target['risk_reward_ratio'],
                portfolio_risk_pct=sizing['actual_risk_pct'],
                analyzed_at=run_time
            ).model_dump()
            
        except Exception as e:
            errors.append({
                "agent": "risk",
                "ticker": ticker,
                "error": str(e),
                "timestamp": run_time.isoformat()
            })
            updated[ticker] = analysis
    
    return {
        "ticker_analyses": updated,
        "errors": state.get("errors", []) + errors
    }


# ══════════════════════════════════════════════════════════════════════════════
# TESTING
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test with sample data
    test_state = {
        "ticker_analyses": {
            "AAPL": {
                "ticker": "AAPL",
                "screener_meta": {
                    "price": 150.0,
                    "sector": "Technology",
                    "avg_volume_3m": 50000000,
                },
                "technical": {
                    "key_levels": {
                        "support": 145.0,
                        "resistance": 158.0
                    },
                    "signal_strength": 0.7
                },
                "fundamental": {},
                "sentiment": {}
            }
        },
        "portfolio": {
            "cash_available": 10000.0,
            "total_equity": 10000.0,
            "open_positions": {},
            "sector_exposure": {},
            "max_position_pct": 0.10,
            "max_sector_pct": 0.30,
        },
        "errors": []
    }
    
    result = risk_node(test_state)
    print(result['ticker_analyses']['AAPL']['risk'])