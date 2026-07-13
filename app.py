import os
import tempfile

import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA

from ingest import add_files_to_store, save_vector_store

st.set_page_config(page_title="AI Research Assistant", page_icon="🔎", layout="wide")
st.title("🔎 AI Research Assistant")
st.caption("Upload documents, ask questions, get answers grounded in your sources. Runs 100% locally with Ollama.")

with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", disabled=not uploaded_files):
        with st.spinner("Reading, chunking, and embedding documents..."):
            tmp_paths = []
            with tempfile.TemporaryDirectory() as tmp_dir:
                for uf in uploaded_files:
                    path = os.path.join(tmp_dir, uf.name)
                    with open(path, "wb") as f:
                        f.write(uf.getbuffer())
                    tmp_paths.append(path)

                try:
                    store = add_files_to_store(
                        tmp_paths, existing_store=st.session_state.get("vector_store")
                    )
                    st.session_state["vector_store"] = store
                    save_vector_store(store)
                    st.success(f"Processed {len(uploaded_files)} file(s).")
                except Exception as e:
                    st.error(f"Error processing files: {e}")

    if "vector_store" in st.session_state:
        st.info("Documents loaded and ready for questions.")

    st.divider()
    st.caption("Powered by Ollama (llama3.2 + nomic-embed-text) - no API key or internet needed after setup.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s}**")

question = st.chat_input("Ask a question about your documents...")

if question:
    if "vector_store" not in st.session_state:
        st.error("Please upload and process at least one document first.")
    else:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = ChatOllama(model="llama3.2", temperature=0)
                    retriever = st.session_state["vector_store"].as_retriever(search_kwargs={"k": 4})

                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=retriever,
                        return_source_documents=True,
                    )

                    result = qa_chain.invoke({"query": question})
                    answer = result["result"]
                    sources = sorted(set(doc.metadata.get("source", "unknown") for doc in result["source_documents"]))

                    st.markdown(answer)
                    with st.expander("Sources"):
                        for s in sources:
                            st.markdown(f"- **{s}**")

                    st.session_state["messages"].append({"role": "assistant", "content": answer, "sources": sources})
                except Exception as e:
                    st.error(f"Error: {e}. Make sure Ollama is running.")