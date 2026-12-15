import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ---------------- Custom LLM API (sapientaiproducts) ---------------- #
    LLM_API_URL: str = os.getenv(
        "LLM_API_URL",
        "https://uat.sapientaiproducts.com/api/v1/llm/chat/completions",
    )
    LLM_API_TOKEN: str = os.getenv("LLM_API_TOKEN", "")
    LLM_APP_TOKEN: str = os.getenv("LLM_APP_TOKEN", "")
    LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

    # ---------------- football-data.org ---------------- #
    FOOTBALL_DATA_API_KEY: str = os.getenv("FOOTBALL_DATA_API_KEY", "")
    FOOTBALL_DATA_BASE_URL: str = os.getenv(
        "FOOTBALL_DATA_BASE_URL", "https://api.football-data.org/v4"
    )
    PL_COMPETITION_CODE: str = os.getenv("PL_COMPETITION_CODE", "PL")

    # ---------------- RAG (Chroma + local embeddings) ---------------- #
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "epl_knowledge")
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )


settings = Settings()
