"""
Extra NLP features:
- summary of a document (Gemini, or a simple extractive summary if no key)
- top keywords using TF-IDF
- sentiment using a Hugging Face model
- intent of the user's question (simple rules)
"""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .llm import ask_llm

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
_sentiment_pipe = None


# ---------------- Summary ----------------

SUMMARY_PROMPT = """Summarise the following document in simple words.
Give:
1. A 3-4 line overview
2. 5 key points as bullet points

Document:
{text}
"""


def split_sentences(text):
    text = re.sub(r"\s*\n\s*", " ", text)
    # split only when a word (not a number like "1.") ends with . ! or ?
    sents = re.split(r"(?<=[a-zA-Z\)'\"][.!?])\s+", text)
    return [s.strip() for s in sents if len(s.split()) > 5]


def extractive_summary(text, n=5):
    """Picks the n sentences that are closest to the whole document
    (TF-IDF cosine similarity). Used when there is no API key."""
    sents = split_sentences(text)
    if len(sents) <= n:
        return " ".join(sents)

    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(sents)
    doc_vector = np.asarray(matrix.mean(axis=0))
    scores = cosine_similarity(matrix, doc_vector).ravel()

    top = sorted(np.argsort(scores)[::-1][:n])  # keep original order
    return "\n".join(f"- {sents[i]}" for i in top)


def summarise(text, llm=None, max_chars=30000):
    if llm is None:
        return extractive_summary(text)
    # Gemini can take long input, but I still cut it to save tokens
    return ask_llm(llm, SUMMARY_PROMPT.format(text=text[:max_chars]))


# ---------------- Keywords ----------------

def top_keywords(text, n=10):
    sents = split_sentences(text) or [text]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    matrix = vec.fit_transform(sents)
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    words = vec.get_feature_names_out()
    top = np.argsort(scores)[::-1][:n]
    return [(words[i], round(float(scores[i]), 2)) for i in top]


# ---------------- Sentiment ----------------

def get_sentiment_pipe():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        from transformers import pipeline
        _sentiment_pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    return _sentiment_pipe


def sentiment(texts):
    """texts = list of strings (chunks). Returns overall label + % split."""
    if isinstance(texts, str):
        texts = [texts]
    texts = [t for t in texts if t.strip()][:40]  # 40 chunks is enough for an idea
    if not texts:
        return {"label": "NEUTRAL", "positive": 0, "negative": 0, "details": []}

    pipe = get_sentiment_pipe()
    results = pipe(texts, truncation=True, max_length=512)

    pos = sum(1 for r in results if r["label"] == "POSITIVE")
    neg = len(results) - pos
    pos_pct = round(100 * pos / len(results))

    # if it is almost half-half I call it neutral/mixed
    if 40 <= pos_pct <= 60:
        label = "MIXED / NEUTRAL"
    else:
        label = "POSITIVE" if pos > neg else "NEGATIVE"

    return {"label": label, "positive": pos_pct, "negative": 100 - pos_pct, "details": results}


# ---------------- Intent ----------------

INTENT_RULES = [
    ("Greeting",    r"^(hi|hello|hey|good (morning|evening))\b"),
    ("Summary",     r"\b(summar\w*|overview|gist|brief|tl;?dr|main points)\b"),
    ("Comparison",  r"\b(compare|comparison|difference|differ|vs\.?|versus|better than)\b"),
    ("Definition",  r"^(what is|what are|define|meaning of)\b"),
    ("List",        r"\b(list|steps|types of|examples of|name all|what are the)\b"),
    # fact lookup must come before explanation, otherwise "how many" matches "how"
    ("Fact lookup", r"^(who|when|where|which|how many|how much|how long)\b"),
    ("Explanation", r"^(why|how)\b|\bexplain\b"),
]


def detect_intent(question):
    q = question.lower().strip()
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, q):
            return intent
    return "General question"
