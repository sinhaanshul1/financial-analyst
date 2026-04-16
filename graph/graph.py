
from agents import *
from datetime import datetime
import pytz
from state import *
from agents.fundamental import fundamental_node
from agents.technical import technical_node
from agents.screener import screener_node
from agents.sentiment import sentiment_node
from agents.config import structured_decision_llm
from agents.prompts import build_decision_prompt
import json





from langgraph.graph import StateGraph, END


state_init = PipelineState(
    runtime_start=datetime.now(pytz.timezone('US/Eastern')),
    mode="screen",
    watchlist=[],
    ticker_analyses={},
    portfolio=None,
    decisions=[],
    errors=[],
    messages=[],
)

graph = StateGraph(PipelineState)
graph.add_node("screener", screener_node)
graph.add_node("technical", technical_node)
graph.add_node("fundamental", fundamental_node)
graph.add_node("sentiment", sentiment_node)

graph.set_entry_point("screener")
graph.add_edge("screener", "technical")
graph.add_edge("technical", "fundamental")
graph.add_edge("fundamental", "sentiment")
graph.add_edge("sentiment", END)

app = graph.compile()

if __name__ == "__main__":
    final_state = app.invoke(state_init)
    final_state['portfolio'] = {
        "cash_available": 200.0,
        "total_equity": 200.0,
        "open_positions": {},
        "sector_exposure": {},  # sector -> % of portfolio
        # User-configurable risk parameters
        "max_position_pct": 0.10,   # 10% max per position
        "max_sector_pct": 0.30,     # 30% max per sector
        "daily_loss_limit": 0.02 ,  # halt if down 2% on the day
        "last_synced": None,
    }

    with open("final_state.json", "w") as f:
        json.dump(final_state, f, indent=4, default=str)
    print("Saved final state to final_state.json")

    prompt = build_decision_prompt(final_state)
    print("Prompt built sending request...")
    # recommendations = structured_decision_llm.invoke(prompt)

    # with open("recommendations.json", "w") as f:
    #     if hasattr(recommendations, 'model_dump_json'):
    #         f.write(recommendations.model_dump_json(indent=4))
    #     else:
    #         json.dump(recommendations, f, indent=4, default=str)
    # print("Saved recommendations to recommendations.json")
    