import yfinance as yf
import feedparser
from edgar import Company
from datetime import datetime, timedelta
import pytz
import time
import trafilatura
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import scipy
import torch

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")



# print(trafilatura.extract(trafilatura.fetch_url("https://trafilatura.readthedocs.io/en/latest/")))

# ── News sources ──────────────────────────────────────────────────────────────

def fetch_yfinance_news(ticker: str) -> list[dict]:
    """Pull recent news from Yahoo Finance."""
    # try:
    t = yf.Ticker(ticker)
    news = t.news or [] 
    data = []
    for n in news[:10]:
        print("Title:", n.get("content", {}).get("title", ""))
        # link = ""
        # if n.get("content", {}).get("clickThroughUrl", {}) is None:
        #     link = "N/A"
        # else:
        #     link = n.get("content", {}).get("clickThroughUrl", {}).get("url", "N/A")
            
        # print("URL:", n.get("content", {}).get("clickThroughUrl", {}))
        data.append({
            "title":     n.get("content", {}).get("title", ""),
            "publisher": n.get("content", {}).get("provider", {}).get("displayName", ""),
            "timestamp": n.get("content", {}).get("pubDate", ""),
            "score":     score_headline(n.get("content", {}).get("title", "")),
            # "link":     link,
            # "content": trafilatura.extract(trafilatura.fetch_url(n.get("content", {}).get("clickThroughUrl", {}).get("url", ""))) if link != "N/A" else "",
            "source":    "yfinance",
        })
    return data
    # except Exception as e:
    #     print(e)
    #     return []


def fetch_google_news_rss(ticker: str, company_name: str) -> list[dict]:
    """
    Pull from Google News RSS — free, no key needed.
    Searches by ticker symbol AND company name for better coverage.
    """
    results = []
    queries = [ticker, company_name.split()[0]]  # e.g. "AAPL" and "Apple"

    for q in queries:
        url = f"https://news.google.com/rss/search?q={q}+stock&hl=en-US&gl=US&ceid=US:en"
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:
                results.append({
                    "title":     entry.get("title", ""),
                    "publisher": entry.get("source", {}).get("title", "Google News"),
                    "timestamp": entry.get("published", ""),
                    "sentiment_score": score_headline(entry.get("title", "")),
                    "link":      entry.get("link", ""),
                    "source":    "google_news",
                })
            time.sleep(0.5)  # be polite to Google
        except Exception:
            continue

    return results


def fetch_edgar_8k(ticker: str, days_back: int = 14) -> list[dict]:
    """
    Pull recent 8-K filings (material events) from SEC EDGAR.
    These are the highest-signal news events — free, no key needed.
    """
    try:
        company  = Company(ticker)
        filings  = company.get_filings(form="8-K").latest(5)
        cutoff   = datetime.now(pytz.timezone('US/Eastern')) - timedelta(days=days_back)
        results  = []

        for f in filings:
            filed_at = f.filing_date
            if hasattr(filed_at, 'date'):
                filed_at = datetime.combine(filed_at, datetime.min.time()).replace(tzinfo=pytz.timezone('US/Eastern'))
            if filed_at >= cutoff:
                results.append({
                    "title":     f"8-K: {f.description or 'Material Event'}",
                    "publisher": "SEC EDGAR",
                    "timestamp": str(f.filing_date),
                    "source":    "edgar_8k",
                    "form":      "8-K",
                })

        return results
    except Exception:
        return []





def score_headline(title: str) -> float:
    """Returns compound sentiment score: -1.0 (very bearish) to 1.0 (very bullish)."""
    preds = []
    preds_proba = []
    tokenizer_kwargs = {"padding": True, "truncation": True, "max_length": 512}
    with torch.no_grad():
        input_sequence = tokenizer(title, return_tensors="pt", **tokenizer_kwargs)
        logits = model(**input_sequence).logits
        scores = {
        k: v
        for k, v in zip(
            model.config.id2label.values(),
            scipy.special.softmax(logits.numpy().squeeze()),
        )
    }
    sentimentFinbert = max(scores, key=scores.get)
    probabilityFinbert = max(scores.values())
    if sentimentFinbert == "positive":
        return probabilityFinbert  # 0.0 to 1.0
    elif sentimentFinbert == "negative":
        return -probabilityFinbert # -1.0 to 0.0
    else:
        return 0.0

# DOES THIS EVEN WORK
def detect_catalyst_flags(articles: list[dict]) -> list[str]:
    """
    Scan headlines for specific catalyst keywords.
    Returns list of detected catalyst types.
    """
    flags = []
    all_text = " ".join(a["title"].lower() for a in articles)

    catalyst_patterns = {
        "earnings_beat":     ["beat", "beats estimates", "topped expectations"],
        "earnings_miss":     ["miss", "missed estimates", "below expectations"],
        "guidance_raise":    ["raises guidance", "raises forecast", "raises outlook"],
        "guidance_cut":      ["cuts guidance", "lowers guidance", "reduces forecast"],
        "upgrade":           ["upgrade", "upgraded to buy", "outperform"],
        "downgrade":         ["downgrade", "downgraded", "underperform", "sell"],
        "buyback":           ["buyback", "share repurchase", "repurchase program"],
        "acquisition":       ["acquires", "acquisition", "merger", "takeover"],
        "fda_catalyst":      ["fda", "approval", "clearance", "clinical trial"],
        "insider_buying":    ["insider buy", "director purchase", "ceo buys"],
        "short_squeeze":     ["short squeeze", "heavily shorted", "short interest"],
        "legal_risk":        ["lawsuit", "investigation", "sec probe", "fraud"],
    }

    for flag, keywords in catalyst_patterns.items():
        if any(kw in all_text for kw in keywords):
            flags.append(flag)

    return flags


# ── Confidence calculation ────────────────────────────────────────────────────

def calculate_confidence(articles: list[dict]) -> float:
    """
    Confidence = how much data we had to work with.
    More sources + more articles = higher confidence.
    """
    source_count  = len(set(a["source"] for a in articles))
    article_count = len(articles)

    # Normalize: 10+ articles from 3+ sources = full confidence
    article_conf = min(article_count / 10, 1.0)
    source_conf  = min(source_count  / 3,  1.0)

    return round((article_conf * 0.6 + source_conf * 0.4), 2)


# ── Main agent function ───────────────────────────────────────────────────────

def sentiment_analysis_node(state: dict) -> dict:
    """
    LangGraph node. Runs sentiment analysis for every ticker
    in ticker_analyses and writes results back to state.
    """
    ticker_analyses = state.get("ticker_analyses", {})
    updated         = {}
    errors          = list(state.get("errors", []))
    run_time        = datetime.now(pytz.utc)

    for ticker, analysis in ticker_analyses.items():
        try:
            # Skip if already analyzed
            if analysis.get("sentiment") is not None:
                updated[ticker] = analysis
                continue

            # ── Fetch company name for better news search ─────────────────
            try:
                info         = yf.Ticker(ticker).info
                company_name = info.get("longName", ticker)
            except Exception:
                company_name = ticker

            # ── Gather articles from all sources ──────────────────────────
            articles = []
            articles += fetch_yfinance_news(ticker)
            articles += fetch_google_news_rss(ticker, company_name)
            articles += fetch_edgar_8k(ticker)

            # Deduplicate by title
            seen   = set()
            unique = []
            for a in articles:
                if a["title"] not in seen:
                    seen.add(a["title"])
                    unique.append(a)
            articles = unique

            if not articles:
                # No news found — neutral with low confidence
                analysis["sentiment"] = {
                    "score":           0.0,
                    "confidence":      0.0,
                    "direction":       "neutral",
                    "catalyst_flags":  [],
                    "news_summary":    "No recent news found.",
                    "sources_scanned": 0,
                    "analyzed_at":     run_time.isoformat(),
                }
                updated[ticker] = analysis
                continue

            # ── Score each headline ───────────────────────────────────────
            scored = []
            for a in articles:
                a["sentiment_score"] = score_headline(a["title"])
                scored.append(a)

            # Weighted average — EDGAR 8-K gets 2x weight (higher signal)
            total_weight = 0.0
            weighted_sum = 0.0
            for a in scored:
                weight        = 2.0 if a["source"] == "edgar_8k" else 1.0
                weighted_sum += a["sentiment_score"] * weight
                total_weight += weight

            aggregate_score = round(weighted_sum / total_weight, 3) if total_weight else 0.0

            # ── Determine direction ───────────────────────────────────────
            if aggregate_score > 0.05:
                direction = "bullish"
            elif aggregate_score < -0.05:
                direction = "bearish"
            else:
                direction = "neutral"

            # ── Detect catalyst flags ─────────────────────────────────────
            catalyst_flags = detect_catalyst_flags(articles)

            # ── Build plain-text summary (top 3 headlines) ────────────────
            top3 = sorted(scored, key=lambda x: abs(x["sentiment_score"]), reverse=True)[:3]
            news_summary = " | ".join(a["title"] for a in top3)

            # ── Write result ──────────────────────────────────────────────
            analysis["sentiment"] = {
                "score":           aggregate_score,
                "confidence":      calculate_confidence(articles),
                "direction":       direction,
                "catalyst_flags":  catalyst_flags,
                "news_summary":    news_summary,
                "sources_scanned": len(articles),
                "analyzed_at":     run_time.isoformat(),
            }

            # Update analysis status
            analysis["last_updated"] = run_time.isoformat()
            updated[ticker] = analysis

            time.sleep(0.3)  # rate limit courtesy pause

        except Exception as e:
            errors.append({
                "agent":     "sentiment",
                "ticker":    ticker,
                "error":     str(e),
                "timestamp": run_time.isoformat(),
            })
            updated[ticker] = analysis

    return {
        "ticker_analyses": updated,
        "errors":          errors,
    }


# ── Test outside LangGraph ────────────────────────────────────────────────────

if __name__ == "__main__":
    pass
    # ALWAYS RETURNS SAME VALUES FOR TRANSFORMER SCORE
    # print(sentiment_analysis_node({
    #     "ticker_analyses": {
    #         "AAPL": {"sentiment": None, "screener_meta": {}},
    #     },
    #     "errors": [],
    # }))
    # test_state = {
    #     "ticker_analyses": {
    #         "AAPL": {"sentiment": None, "screener_meta": {}},
    #         "NVDA": {"sentiment": None, "screener_meta": {}},
    #     },
    #     "errors": [],
    # }
    # result = sentiment_analysis_node(test_state)
    # for ticker, analysis in result["ticker_analyses"].items():
    #     s = analysis["sentiment"]
    #     print(f"\n{ticker}: {s['direction']} ({s['score']:.3f}) "
    #           f"conf={s['confidence']} sources={s['sources_scanned']}")
    #     print(f"  Flags: {s['catalyst_flags']}")
    #     print(f"  Summary: {s['news_summary'][:100]}...")