import os
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.docstore.document import Document

from pypdf import PdfReader
import docx

VECTOR_STORE_PATH = "faiss_index"


def load_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_docx(file_path: str) -> str:
    doc = docx.Document(file_path)
    return "\n".join(p.text for p in doc.paragraphs)


def load_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text, source_name, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        Document(page_content=chunk, metadata={"source": source_name, "chunk_id": i})
        for i, chunk in enumerate(chunks)
    ]


def get_embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")


def build_vector_store(documents):
    embeddings = get_embeddings()
    return FAISS.from_documents(documents, embeddings)


def save_vector_store(store, path=VECTOR_STORE_PATH):
    store.save_local(path)


def load_vector_store(path=VECTOR_STORE_PATH):
    embeddings = get_embeddings()
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def add_files_to_store(file_paths, existing_store=None):
    all_docs = []
    for file_path in file_paths:
        text = load_file(file_path)
        if not text.strip():
            continue
        source_name = os.path.basename(file_path)
        all_docs.extend(chunk_text(text, source_name))

    if not all_docs:
        raise ValueError("No extractable text found in the provided files.")

    if existing_store is None:
        return build_vector_store(all_docs)
    else:
        embeddings = get_embeddings()
        new_store = FAISS.from_documents(all_docs, embeddings)
        existing_store.merge_from(new_store)
        return existing_store