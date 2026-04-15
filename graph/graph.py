
from agents import *
from datetime import datetime
import pytz
from state import *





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
graph.set_entry_point("screener")
graph.add_edge("screener", "technical")
graph.add_edge("technical", END)
app = graph.compile()

if __name__ == "__main__":
    final_state = app.invoke(state_init)
    
    import pprint
    print("\n=== FINAL PIPELINE STATE ===")
    pprint.pprint(final_state)