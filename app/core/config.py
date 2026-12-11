from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIM = 384


class Settings(BaseSettings):
    """Environment-based application configuration.

    Secrets are never hardcoded: LLM/API/LangSmith keys come from the environment
    or an uncommitted .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_name: str = "Investment Research Agent"
    environment: Literal["dev", "test", "prod"] = "dev"
    version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg2://invest:invest@localhost:5434/invest"
    data_dir: str = "./data"
    max_upload_mb: int = 80
    auto_init_db: bool = False

    # Authentication. API keys are hashed in the database; demo keys are seeded
    # from env vars (see scripts/seed_users.py) and never committed here.
    auth_mode: Literal["api_key", "dev"] = "api_key"
    demo_mode: bool = False
    demo_equity_key: str = ""
    demo_esg_key: str = ""
    demo_credit_key: str = ""
    demo_admin_key: str = ""

    # OpenAI-compatible LLM (default: DeepSeek).
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-flash"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 2

    # Retrieval / embeddings.
    embedding_backend: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_threads: int = 6
    embedding_batch_size: int = 64
    # Dense vectors are CPU-expensive on 15k pages. All documents are always
    # full-text indexed; dense vectors are built for these companies (empty
    # list = dense for every company).
    dense_embedding_companies: list[str] = Field(default_factory=lambda: ["Sanofi"])
    chunk_size: int = 1200
    chunk_overlap: int = 200
    retrieval_top_k: int = 8
    retrieval_candidates: int = 40
    rrf_k: int = 60

    # Ingestion. Table detection is CPU-heavy on 15k pages, so it is enabled
    # for the focal company by default; other PDFs keep full text and can be
    # queried with on-demand table extraction.
    extract_tables: bool = True
    table_extraction_companies: list[str] = Field(default_factory=lambda: ["Sanofi"])
    table_page_keywords: str = (
        "revenue|sales|income|earnings|balance sheet|cash flow|key figures|"
        "consolidated|financial statements|employees|workforce|emissions|scope 1|"
        "scope 2|scope 3|sustainability|esg|dividend|capital expenditure|capex|"
        "ebit|ebitda|margin|per share"
    )

    # LangSmith tracing (optional).
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "investment-research-agent"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Optional LightRAG knowledge-graph index (disabled by default; the
    # package is only imported when a graph query is actually attempted).
    lightrag_enabled: bool = False
    lightrag_dir: str = "./data/lightrag"
    lightrag_workspace: str = "investment_research"
    lightrag_companies: list[str] = Field(default_factory=lambda: ["Sanofi"])
    lightrag_max_chunks: int = Field(default=250, ge=1, le=5000)
    lightrag_mode: Literal["local", "global", "hybrid", "naive", "mix"] = "hybrid"
    lightrag_gleaning: int = Field(default=0, ge=0, le=2)
    lightrag_max_async: int = Field(default=2, ge=1, le=16)
    lightrag_top_k: int = Field(default=10, ge=1, le=100)
    lightrag_chunk_top_k: int = Field(default=10, ge=1, le=100)
    lightrag_max_context_tokens: int = Field(default=8000, ge=256)
    lightrag_query_timeout: float = 60.0
    lightrag_index_timeout: float = 3600.0

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"])
    evaluation_top_k: int = 5

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_lt_size(cls, v: int, info) -> int:  # type: ignore[no-untyped-def]
        size = info.data.get("chunk_size", 1200)
        if v >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def table_keyword_list(self) -> list[str]:
        return [k.strip().lower() for k in self.table_page_keywords.split("|") if k.strip()]

    @property
    def lightrag_index_dir(self) -> Path:
        """Directory holding one workspace's LightRAG storages and source map."""
        return Path(self.lightrag_dir) / self.lightrag_workspace

    @property
    def lightrag_source_map_path(self) -> Path:
        return self.lightrag_index_dir / "source_map.json"

    @property
    def lightrag_configured(self) -> bool:
        """True only when the feature is enabled, an index exists and the
        optional dependency is importable. Never imports the package itself."""
        if not self.lightrag_enabled:
            return False
        if not self.lightrag_source_map_path.is_file():
            return False
        return find_spec("lightrag") is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
