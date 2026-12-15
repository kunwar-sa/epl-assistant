"""
Local, free RAG store using Chroma + sentence-transformers embeddings.

This holds supplementary knowledge (club history, stadium info, rules/trivia)
that isn't covered by the live football-data.org standings/stats API, e.g.
"Who has won the most Premier League titles?" or "Tell me about Arsenal's
stadium".
"""
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from epl_app.config import settings
from epl_app.logger import get_logger

logger = get_logger("rag")

_embeddings = None
_vectorstore = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")
        _embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)
    return _embeddings


def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )
    return _vectorstore


def ingest_documents(documents: List[Document], reset: bool = False) -> int:
    store = get_vectorstore()
    if reset:
        try:
            existing = store.get()
            ids = existing.get("ids", [])
            if ids:
                store.delete(ids=ids)
                logger.info(f"Cleared {len(ids)} existing documents from Chroma before re-ingesting.")
        except Exception as e:
            logger.warning(f"Could not clear existing collection (continuing anyway): {e}")
    store.add_documents(documents)
    logger.info(f"Ingested {len(documents)} documents into Chroma.")
    return len(documents)


def query_knowledge(question: str, k: int = 3) -> List[Document]:
    store = get_vectorstore()
    return store.similarity_search(question, k=k)


def summarize_knowledge(docs: List[Document]) -> str:
    if not docs:
        return "No relevant background knowledge found."
    lines = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        lines.append(f"[{source}] {d.page_content}")
    return "\n\n".join(lines)
