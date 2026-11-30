"""
The RAG part.
Steps:
  1. search the store for chunks related to the question
  2. put those chunks + last few chat messages in the prompt
  3. send to Gemini and get the answer with [1], [2] style citations
"""

from .llm import ask_llm

PROMPT = """You are IntelliAssist, an assistant that answers questions from the user's documents.

Rules:
- Use ONLY the context below. Don't use outside knowledge.
- After each fact, write the context number in square brackets, like [1] or [2].
- If the answer is not in the context, say: "I could not find this in the uploaded documents."
- Keep the answer short and clear.

Context:
{context}

Previous chat:
{history}

Question: {question}

Answer:"""


def format_context(chunks):
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}] (from {c['source']}, page {c['page']})\n{c['text']}")
    return "\n\n".join(lines)


def format_history(history, last_n=3):
    # only the last few turns, otherwise the prompt becomes too big
    if not history:
        return "None"
    turns = history[-last_n * 2:]
    return "\n".join(f"{m['role']}: {m['content']}" for m in turns)


def answer_question(question, store, llm, history=None, k=4, min_score=0.0):
    chunks = store.search(question, k=k)
    chunks = [c for c in chunks if c["score"] > min_score]

    if not chunks:
        return {"answer": "I could not find anything related to this in the uploaded documents.",
                "sources": []}

    if llm is None:
        # offline mode: no API key, so just show the best match
        best = chunks[0]
        answer = ("**(Offline mode - add a Gemini API key for full answers.)**\n\n"
                  f"Most relevant part I found:\n\n> {best['text'][:700]} [1]")
        return {"answer": answer, "sources": chunks}

    prompt = PROMPT.format(
        context=format_context(chunks),
        history=format_history(history),
        question=question,
    )
    answer = ask_llm(llm, prompt)
    return {"answer": answer, "sources": chunks}
