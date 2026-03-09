
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # Ollama (fully local — no API key!)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # Database
    chroma_db_path: str = "./chroma_db"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    max_chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100

    # Retrieval
    top_k_retrieval: int = 6
    rerank_top_k: int = 3
    similarity_threshold: float = 0.3

    # LLM
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]

@lru_cache()
def get_settings() -> Settings:
    return Settings()

