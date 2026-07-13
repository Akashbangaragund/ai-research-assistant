# AI Research Assistant (RAG with LLMs)

A smart research assistant that answers questions using real-time retrieval
from your uploaded documents (PDF, DOCX, TXT).

## Tech Stack
Python, LangChain, OpenAI API, FAISS, Streamlit

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your OpenAI API key** (optional — you can also paste it in the app sidebar):
   Create a `.env` file in this folder:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

4. **Run the app**:
   ```bash
   streamlit run app.py
   ```
   This opens the app in your browser at `http://localhost:8501`.

## How to Use

1. Enter your OpenAI API key in the sidebar (if not set via `.env`).
2. Upload one or more PDF/DOCX/TXT files.
3. Click **Process Documents** — this chunks the text, generates embeddings,
   and builds a FAISS vector index.
4. Ask questions in the chat box. Answers are generated only from the
   retrieved chunks, with sources shown in an expandable panel.

## How It Works (RAG Pipeline)

1. **Load** — `ingest.py` extracts raw text from PDF/DOCX/TXT.
2. **Chunk** — Text is split into ~1000-character overlapping chunks
   (`RecursiveCharacterTextSplitter`) so retrieval stays precise.
3. **Embed** — Each chunk is embedded with OpenAI's
   `text-embedding-3-small` model.
4. **Store** — Embeddings are indexed in FAISS for fast similarity search.
5. **Retrieve** — On a question, the top-k most similar chunks are pulled
   from FAISS.
6. **Generate** — The chunks + question are passed to `gpt-4o-mini` via
   LangChain's `RetrievalQA` chain, which grounds the answer in your
   documents and returns source citations.

## Extending This Project

- Swap FAISS for **Chroma** or **Pinecone** for persistent/cloud storage.
- Add **web search retrieval** (e.g. Tavily or SerpAPI) alongside document
  retrieval for hybrid RAG.
- Add **conversation memory** so follow-up questions use chat history
  (`ConversationalRetrievalChain`).
- Deploy on **Streamlit Community Cloud** for a live demo link to put on
  your resume.

## Resume Line
"Built a RAG-based research assistant using LangChain, OpenAI embeddings,
and FAISS, with a Streamlit interface supporting multi-format document
ingestion and source-cited question answering."
