"""
Run this script once (or whenever documents change) to index company docs into the vector store.
Usage: python ingest.py
"""

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from config import DOCS_DIR, VECTOR_STORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
}


def load_documents(docs_dir: Path) -> list:
    docs = []
    for path in docs_dir.rglob("*"):
        if path.suffix.lower() not in LOADERS:
            continue
        loader_cls = LOADERS[path.suffix.lower()]
        try:
            loader = loader_cls(str(path))
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source"] = path.name
            docs.extend(loaded)
            print(f"  Loaded: {path.name} ({len(loaded)} page(s))")
        except Exception as e:
            print(f"  Skipped {path.name}: {e}")
    return docs


def main():
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True)
        print(f"Created {DOCS_DIR}. Add company documents there and re-run.")
        return

    print("Loading documents...")
    documents = load_documents(DOCS_DIR)
    if not documents:
        print("No documents found. Add .pdf, .docx, or .txt files to documents/")
        return

    print(f"\nSplitting {len(documents)} document(s) into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("\nEmbedding and storing in FAISS...")
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    store.save_local(str(VECTOR_STORE_DIR))
    print(f"Done. Vector store saved to {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    main()
