"""
IntelliAssist AI - Smart Document AI Assistant
Main Streamlit file. Run with:  streamlit run app.py
"""

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from rag.analysis import detect_intent, sentiment, summarise, top_keywords
from rag.chain import answer_question
from rag.llm import get_llm
from rag.loader import load_file
from rag.vectorstore import load_embeddings, make_store, split_into_chunks

st.set_page_config(page_title="IntelliAssist AI", page_icon="📄", layout="wide")


# ---------- cached things (loaded only once) ----------

@st.cache_resource(show_spinner="Loading embedding model (first time takes ~1 min)...")
def cached_embeddings():
    return load_embeddings()


@st.cache_resource
def cached_llm():
    return get_llm()


# ---------- session state ----------

defaults = {
    "messages": [],     # chat history
    "store": None,      # vector store
    "docs": {},         # file name -> full text
    "chunks": [],
    "file_names": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

llm = cached_llm()


# ---------- sidebar ----------

with st.sidebar:
    st.title("📄 IntelliAssist AI")
    st.caption("Upload your documents and ask questions from them.")

    files = st.file_uploader("Upload PDF / TXT / DOCX", type=["pdf", "txt", "docx"],
                             accept_multiple_files=True)

    mode_label = st.radio("Search method", ["BERT embeddings (semantic)", "TF-IDF (keyword)"])
    mode = "bert" if mode_label.startswith("BERT") else "tfidf"
    top_k = st.slider("Chunks to use per answer", 2, 8, 4)

    if st.button("Process documents", type="primary", use_container_width=True):
        if not files:
            st.warning("Please upload at least one file first.")
        else:
            all_pages, docs = [], {}
            with st.spinner("Reading files..."):
                for f in files:
                    try:
                        pages = load_file(f.name, f.getvalue())
                    except Exception as e:
                        st.error(f"Could not read {f.name}: {e}")
                        continue
                    if not pages:
                        st.warning(f"{f.name} has no readable text (maybe a scanned PDF).")
                        continue
                    all_pages.extend(pages)
                    docs[f.name] = "\n".join(p["text"] for p in pages)

            if all_pages:
                with st.spinner("Creating chunks and embeddings..."):
                    chunks = split_into_chunks(all_pages)
                    emb = cached_embeddings() if mode == "bert" else None
                    store = make_store(mode, emb)
                    store.build(chunks)

                st.session_state.update(store=store, docs=docs, chunks=chunks,
                                        file_names=list(docs.keys()))
                st.success(f"Done! {len(docs)} file(s), {len(chunks)} chunks.")

    if st.session_state.store:
        st.markdown("**Loaded files:**")
        for name in st.session_state.file_names:
            st.markdown(f"- {name}")
        st.caption(f"Search: {st.session_state.store.name}")

    st.divider()
    if llm:
        st.success("Gemini connected ✅")
    else:
        st.warning("No API key - running in offline mode. Add GOOGLE_API_KEY in .env")

    if st.session_state.messages:
        st.download_button(
            "Download chat history",
            data=json.dumps(st.session_state.messages, indent=2),
            file_name=f"chat_{datetime.now():%Y%m%d_%H%M}.json",
            mime="application/json",
            use_container_width=True,
        )
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ---------- helper to show sources ----------

def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']} - page {s['page']}**  ·  match score: `{s['score']}`")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


# ---------- main area ----------

st.header("IntelliAssist AI: Smart Document Assistant")

if not st.session_state.store:
    st.info("👈 Start by uploading documents in the sidebar and clicking **Process documents**.")
    st.stop()

tab_chat, tab_summary, tab_insights, tab_search = st.tabs(
    ["💬 Chat", "📝 Summary", "📊 Insights", "🔎 Semantic Search"])


# ----- Chat tab -----
with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "user" and msg.get("intent"):
                st.caption(f"Intent: {msg['intent']}")
            if msg.get("sources"):
                show_sources(msg["sources"])

    question = st.chat_input("Ask something about your documents...")
    if question:
        intent = detect_intent(question)
        st.session_state.messages.append({"role": "user", "content": question, "intent": intent})
        with st.chat_message("user"):
            st.markdown(question)
            st.caption(f"Intent: {intent}")

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if intent == "Greeting":
                    result = {"answer": "Hi! Ask me anything about the uploaded documents.", "sources": []}
                elif intent == "Summary" and len(st.session_state.docs) == 1:
                    # if user asks for summary in chat, summarise the whole file
                    text = next(iter(st.session_state.docs.values()))
                    result = {"answer": summarise(text, llm), "sources": []}
                else:
                    try:
                        result = answer_question(question, st.session_state.store, llm,
                                                 history=st.session_state.messages[:-1], k=top_k)
                    except Exception as e:
                        result = {"answer": f"Something went wrong while answering: {e}", "sources": []}

            st.markdown(result["answer"])
            show_sources(result["sources"])

        st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                          "sources": result["sources"]})


# ----- Summary tab -----
with tab_summary:
    doc_name = st.selectbox("Choose a document", st.session_state.file_names, key="sum_doc")
    if st.button("Generate summary"):
        with st.spinner("Summarising..."):
            try:
                summary = summarise(st.session_state.docs[doc_name], llm)
            except Exception as e:
                summary = f"Could not summarise: {e}"
        if llm is None:
            st.caption("Offline mode: showing the most important sentences (extractive summary).")
        st.markdown(summary)


# ----- Insights tab -----
with tab_insights:
    doc_name = st.selectbox("Choose a document", st.session_state.file_names, key="ins_doc")
    text = st.session_state.docs[doc_name]
    doc_chunks = [c["text"] for c in st.session_state.chunks if c["source"] == doc_name]

    c1, c2, c3 = st.columns(3)
    c1.metric("Words", f"{len(text.split()):,}")
    c2.metric("Chunks", len(doc_chunks))
    c3.metric("Reading time", f"{max(1, len(text.split()) // 200)} min")

    st.subheader("Top keywords (TF-IDF)")
    kw = top_keywords(text, n=12)
    st.bar_chart(pd.DataFrame(kw, columns=["keyword", "score"]).set_index("keyword"))

    st.subheader("Sentiment")
    if st.button("Run sentiment analysis"):
        with st.spinner("Running sentiment model..."):
            try:
                res = sentiment(doc_chunks)
                a, b, c = st.columns(3)
                a.metric("Overall", res["label"])
                b.metric("Positive chunks", f"{res['positive']}%")
                c.metric("Negative chunks", f"{res['negative']}%")
            except Exception as e:
                st.error(f"Sentiment model could not run: {e}")


# ----- Search tab -----
with tab_search:
    query = st.text_input("Search across all documents (no AI answer, just the matching parts)")
    if query:
        for r in st.session_state.store.search(query, k=top_k):
            st.markdown(f"**{r['source']} - page {r['page']}**  ·  score `{r['score']}`")
            st.write(r["text"])
            st.divider()
