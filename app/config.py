import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

load_dotenv(ENV_PATH)


def get_openai_api_key() -> str:
    load_dotenv(ENV_PATH)
    return os.getenv("OPENAI_API_KEY", "").strip()


def has_openai_api_key() -> bool:
    key = get_openai_api_key()
    return bool(key and key != "sk-your-key-here")

OPENAI_API_KEY: str = get_openai_api_key()

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

EMBEDDING_MODEL: str = "text-embedding-3-small"
LLM_MODEL: str = "gpt-4o-mini"
RETRIEVER_K: int = 4
