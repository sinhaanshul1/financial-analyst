import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from .schema import FinalTradeList
from typing import List

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
print(api_key)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, google_api_key=api_key)

# Bind the LLM to your specific Pydantic schema
structured_decision_llm = llm.with_structured_output(FinalTradeList)

SCREENER_CONFIG = {
    "price_min": 10.0,
    "price_max": 200.0,
    "volume_min": 100_000,
    "market_cap_min": 500_000_000,
    "52wk_min_pct_change": 0.0,
    "beta_min": 0.8,
    "beta_max": 2.5,
    "region": "us",
    "volume_surge_min": 1.5,
}