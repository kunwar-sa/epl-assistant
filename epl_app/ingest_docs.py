"""
One-time (or re-runnable) ingestion script: loads the .txt files in
epl_app/data/ into the local Chroma vector store.

Usage:
    python -m epl_app.ingest_docs
"""
import os
from glob import glob

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from epl_app.rag import ingest_documents
from epl_app.logger import get_logger

logger = get_logger("ingest_docs")

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")


def main():
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    txt_files = glob(os.path.join(DATA_FOLDER, "*.txt"))
    if not txt_files:
        logger.warning(f"No .txt files found in {DATA_FOLDER}")
        return

    all_documents = []
    for file_path in txt_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = text_splitter.split_text(content)
        filename = os.path.basename(file_path)
        metadata = {"source": filename}

        for chunk in chunks:
            all_documents.append(Document(page_content=chunk, metadata=metadata))

    count = ingest_documents(all_documents, reset=True)
    print(f"Ingested {count} chunks from {len(txt_files)} files into Chroma.")


if __name__ == "__main__":
    main()
