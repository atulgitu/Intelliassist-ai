# IntelliAssist AI – Smart Document AI Assistant

Major Project (Artificial Intelligence) – LaunchED Internship
Made by **Atul Raushan**, B.Tech CSE, UPES

IntelliAssist AI is a chatbot where you upload your own documents (PDF, TXT, DOCX) and ask questions from them. It finds the right part of the document and answers from it, and it also shows which file and page the answer came from. It can also summarise a document, show the top keywords and tell the overall sentiment.

I made this because when I have many PDFs and notes before exams, finding one small thing takes a lot of time. Normal ChatGPT doesn't know what's inside my files, and the paid tools are costly.

---

## Features

| Feature | How it is done |
|---|---|
| Upload PDF / TXT / DOCX | `pypdf` and `python-docx` |
| Chatbot with RAG | LangChain + Gemini API |
| Semantic search | MiniLM (BERT based) embeddings stored in FAISS |
| Keyword search | TF-IDF (scikit-learn), can switch from the sidebar |
| Summary | Gemini (or TF-IDF extractive summary if no API key) |
| Sentiment analysis | Hugging Face DistilBERT (SST-2) |
| Intent detection | Rule based (greeting, summary, comparison, fact lookup etc.) |
| Source citations | File name, page number and match score under each answer |
| Conversation history | Kept in session, can be downloaded as JSON |
| Web UI | Streamlit |

## How it works

```
 Upload files ─► Extract text ─► Split into chunks (800 chars, 150 overlap)
                                          │
                                          ▼
                           Convert chunks to embeddings (MiniLM)
                                          │
                                          ▼
                                    Store in FAISS
                                          │
 User question ─► embed question ─► find top 4 similar chunks
                                          │
                                          ▼
                  Prompt = chunks + last chat + question ─► Gemini
                                          │
                                          ▼
                          Answer with [1] [2] citations + sources
```

## Folder structure

```
intelliassist-ai/
├── app.py              # Streamlit app (UI)
├── evaluate.py         # runs test questions and gives accuracy numbers
├── rag/
│   ├── loader.py       # reading PDF/TXT/DOCX
│   ├── vectorstore.py  # chunking, BERT+FAISS search, TF-IDF search
│   ├── chain.py        # RAG prompt and answer
│   ├── llm.py          # Gemini connection
│   └── analysis.py     # summary, keywords, sentiment, intent
├── sample_docs/        # 3 sample files for testing
├── requirements.txt
└── .env.example
```

## How to run

1. Clone the repo and go inside the folder
   ```bash
   git clone https://github.com/<your-username>/intelliassist-ai.git
   cd intelliassist-ai
   ```
2. Make a virtual environment and install packages (Python 3.10 – 3.12)
   ```bash
   python -m venv venv
   venv\Scripts\activate        # on Windows
   # source venv/bin/activate   # on Mac/Linux
   pip install -r requirements.txt
   ```
3. Get a free Gemini API key from https://aistudio.google.com/apikey.
   Copy `.env.example` to `.env` and paste the key.
4. Run the app
   ```bash
   streamlit run app.py
   ```
5. Upload the files from `sample_docs/` and click **Process documents**.

The first run downloads the MiniLM and DistilBERT models (around 330 MB total), so it takes a minute.

Without an API key the app still runs in offline mode: search, keywords and sentiment work, and the chat shows the best matching text instead of a written answer.

## Evaluation

```bash
python evaluate.py
```
It asks 20 test questions on the sample documents and checks if the correct chunk is found (Hit@1, Hit@4, MRR) for both TF-IDF and BERT. If the API key is set, it also checks the final answers and whether the bot refuses questions that are not in the documents. Results get saved in `eval_results.csv` and `eval_answers.csv`.

## Deploy on Streamlit Cloud

1. Push this repo to GitHub (the `.env` file is in `.gitignore`, so the key won't be uploaded).
2. Go to https://share.streamlit.io, click **New app**, select the repo and `app.py`.
3. In **Advanced settings → Secrets**, add
   ```
   GOOGLE_API_KEY = "your-key"
   ```
4. Deploy.

## Problems I faced

- **PDF text was broken into lines** in the middle of sentences, so the chunks were messy. I fixed it with a regex that joins a line to the next one if it doesn't end with a full stop.
- **Scores from FAISS** were distances, not similarity, so a smaller number meant a better match, which was confusing in the UI. I normalized the embeddings and converted the distance into cosine similarity.
- **The model made up answers** when the question wasn't in the documents. I changed the prompt so it only uses the given context and says "I could not find this" otherwise.
- **The embedding model loaded again on every click**, which made the app slow. I used `st.cache_resource` so it loads only once.
- **"How many…" questions were detected as "Explanation"** because the rule for "how" came first. I changed the order of the rules.

## Future scope

- OCR for scanned PDFs (pytesseract)
- Hindi and other language support with a multilingual embedding model
- Saving the FAISS index and chat history in a database so they stay after refresh
- User login
