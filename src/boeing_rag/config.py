from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/boeing_rag"
    redis_url: str | None = None
    query_cache_ttl_seconds: int = 300
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "boeing_reports"

    boeing_pdf_dir: Path = Path("data/sample_pdfs")
    parsed_dir: Path = Path("data/parsed")
    page_image_dir: Path = Path("data/pages")
    context_cache_dir: Path = Path("data/context_cache")
    upload_dir: Path = Path("data/uploads")

    # Keep the historical attribute names while accepting the current
    # OpenAI-compatible environment variables.
    nebius_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NEBIUS_API_KEY", "OPENAI_API_KEY"),
    )
    nebius_base_url: str = Field(
        default="https://api.studio.nebius.com/v1",
        validation_alias=AliasChoices("NEBIUS_BASE_URL", "OPENAI_BASE_URL"),
    )
    nebius_embed_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NEBIUS_EMBED_MODEL", "EMBEDDING_MODEL"),
    )
    nebius_chat_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NEBIUS_CHAT_MODEL", "OPENAI_MODEL"),
    )
    nebius_vision_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("NEBIUS_VISION_MODEL", "VISION_MODEL"),
    )

    answer_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ANSWER_API_KEY"),
    )
    answer_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ANSWER_BASE_URL"),
    )
    answer_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ANSWER_MODEL"),
    )
    embedding_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EMBEDDING_API_KEY"),
    )
    embedding_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EMBEDDING_BASE_URL"),
    )
    embedding_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EMBEDDING_API_MODEL"),
    )

    local_embed_dim: int = 1024
    reranker_provider: str = "lexical"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    sparse_model: str = "Qdrant/bm25"
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"
    contextual_retrieval: bool = True
    contextual_prompt_version: str = "contextual-v1"
    contextual_context_chars: int = 12000
    contextual_chunk_chars: int = 2200
    contextual_max_tokens: int = 140

    vector_top_k: int = 40
    lexical_top_k: int = 40
    rerank_top_k: int = 12
    answer_context_chunks: int = 8
    answer_max_tokens: int = 1400
    strict_grounded_faq: bool = True
    human_handoff_auto_connect_enabled: bool = True
    human_handoff_auto_connect_seconds: int = 10
    human_handoff_auto_agent_name: str = "值班客服"

    chunk_strategy: str = "parent_child"
    chunk_target_chars: int = 1400
    chunk_overlap_chars: int = 200
    parent_chunk_target_chars: int = 1800
    child_chunk_target_chars: int = 350
    child_chunk_overlap_chars: int = 80
    child_chunk_min_chars: int = 80
    semantic_min_chunk_chars: int = 300
    semantic_breakpoint_percentile: float = 70.0
    semantic_min_breakpoint_distance: float = 0.15
    semantic_max_sentences: int = 300
    min_page_text_chars_for_ocr: int = 80
    docling_do_ocr: bool = False
    auto_ocr: bool = True
    visual_parse: bool = False
    visual_parse_max_pages: int = 4
    visual_parse_timeout_seconds: float = 90.0
    visual_parse_include_all_image_pages: bool = False

    milvus_uri: str = Field(
        default="http://localhost:19530",
        validation_alias=AliasChoices(
            "BOEING_RAG_MILVUS_URI",
            "MILVUS_URI",
        ),
    )
    milvus_token: str | None = None
    milvus_collection: str = "logistics_customer_service"
    hybrid_fetch_k: int = 50
    rrf_k: int = 60
    retrieval_candidate_k: int = 50
    query_rewrite_enabled: bool = True
    query_rewrite_max_queries: int = 3

    @property
    def use_nebius_embeddings(self) -> bool:
        return bool(
            (self.embedding_api_key or self.nebius_api_key)
            and (self.embedding_model or self.nebius_embed_model)
        )

    @property
    def use_nebius_chat(self) -> bool:
        return bool(
            (self.answer_api_key or self.nebius_api_key)
            and (self.answer_model or self.nebius_chat_model)
        )

    @property
    def use_nebius_vision(self) -> bool:
        return bool(self.nebius_api_key and self.nebius_vision_model)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    settings.page_image_dir.mkdir(parents=True, exist_ok=True)
    settings.context_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
