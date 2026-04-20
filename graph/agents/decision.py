import os
from dotenv import load_dotenv
from .prompts import build_decision_prompt
from .config import structured_decision_llm
from .schema import PipelineState, TradeDecision

def decision_node(state: PipelineState) -> list[TradeDecision]:
    """
    The Decision Agent node.
    Reads in the full state, builds a comprehensive prompt, and calls the LLM to get trade decisions.
    """
    

    prompt = build_decision_prompt(state)

    recommendations = structured_decision_llm.invoke(prompt)
    return recommendations