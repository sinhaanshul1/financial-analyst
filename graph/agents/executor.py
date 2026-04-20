from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")



API_KEY = api_key
SECRET_KEY = secret_key

# IMPORTANT: Set paper=True for paper trading!
trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
account = trading_client.get_account()

def execution_node(state: List[TradingDecision]) -> None:
    """
    The Execution Agent node.
    Takes in the list of trade decisions and executes them via the Alpaca API.
    Always uses bracket orders for buy decisions to ensure risk management.
    """
    for decision in state:
        if decision.decision in ("strong_buy", "buy"):
            # Validate that stop_loss and take_profit are set
            if not decision.stop_loss or not decision.take_profit:
                print(f"ERROR: {decision.ticker} missing stop_loss or take_profit. Skipping order.")
                continue
            
            # Calculate quantity based on position size
            qty = decision.position_size_usd / decision.entry_price if decision.entry_price else 1
            
            # ALWAYS use bracket orders for risk management
            order_request = MarketOrderRequest(
                symbol=decision.ticker,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,  # Good-Till-Cancelled so stop/take profit remain active
                order_class=OrderClass.BRACKET,
                stop_loss=StopLossRequest(
                    stop_price=decision.stop_loss  # Sells if price drops to this level
                ),
                take_profit=TakeProfitRequest(
                    limit_price=decision.take_profit  # Sells if price rises to this level
                )
            )
            
            try:
                order = trading_client.submit_order(order_request)
                print(f" Bracket order placed for {decision.ticker}:")
                print(f"  - Buy: {qty} shares")
                print(f"  - Stop Loss: ${decision.stop_loss}")
                print(f"  - Take Profit: ${decision.take_profit}")
                print(f"  - Order ID: {order.id}")
            except Exception as e:
                print(f" Error placing buy order for {decision.ticker}: {e}")
        
        elif decision.decision == "sell":
            try:
                # Get current position for the ticker
                position = trading_client.get_open_position(decision.ticker)
                qty = float(position.qty)
                
                # Cancel any open orders for this symbol first (stop-loss/take-profit)
                open_orders = trading_client.get_orders(
                    status='open',
                    symbols=[decision.ticker]
                )
                for order in open_orders:
                    trading_client.cancel_order_by_id(order.id)
                    print(f"Cancelled existing order {order.id} for {decision.ticker}")
                
                # Submit market sell order for entire position
                sell_order_request = MarketOrderRequest(
                    symbol=decision.ticker,
                    qty=qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY
                )
                order = trading_client.submit_order(sell_order_request)
                print(f" Sell order placed for {decision.ticker}: {order.id}")
                
            except Exception as e:
                print(f" No open position or error for {decision.ticker}: {e}")
        
        # 'watch' and 'pass' decisions do not trigger orders
if __name__ == "__main__":
    pass
    