"""
Connects to the Gemini API through LangChain.
I used Gemini because the free tier is enough for this project.

If there is no API key, get_llm() returns None and the app still works
in "offline mode" (it shows the best matching text instead of a written answer).
"""

import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_api_key():
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    # on Streamlit Cloud the key is kept in Secrets, not in .env
    try:
        import streamlit as st
        return st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return None


def get_llm(temperature=0.2):
    key = get_api_key()
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
            # max_retries=1 and timeout so an error shows on screen instead of hanging
    return ChatGoogleGenerativeAI(model=DEFAULT_MODEL, google_api_key=key, temperature=temperature,
                                  max_retries=1, timeout=40)
       

def ask_llm(llm, prompt):
    reply = llm.invoke(prompt)
    content = reply.content
    # newer versions sometimes return a list of parts instead of a string
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content.strip()
