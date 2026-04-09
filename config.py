"""
Загрузка настроек из окружения. Секреты только через .env (не коммитить).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class EmbeddingSettings:
    """Минимальный набор для Embedding API (без Pinecone)."""

    openai_key: str
    openai_base_url: str
    embedding_model: str


@dataclass(frozen=True)
class Settings(EmbeddingSettings):
    """Полные настройки проекта: эмбеддинги + Pinecone + поиск."""

    pinecone_api_key: str
    pinecone_index_name: str
    top_k_default: int
    pinecone_cloud: str
    pinecone_region: str
    pinecone_env: str | None
    pinecone_vector_dimension: int
    pinecone_metric: str
    # Поиск: пул кандидатов из Pinecone → отсечение по score → не больше max_results
    search_min_score: float
    search_max_results: int
    search_candidate_pool: int
    # Оставлять только строки с score не ниже (лучший_score − gap); 0 = выключено
    search_relative_gap: float


def _require(name: str) -> str:
    value = os.getenv(name)
    if value is None or not str(value).strip():
        raise RuntimeError(
            f"Отсутствует обязательная переменная окружения: {name}. "
            f"Скопируйте .env.example в .env и заполните значения."
        )
    return str(value).strip()


def load_embedding_settings() -> EmbeddingSettings:
    """Только переменные для Embedding API — для test.py без Pinecone."""
    return EmbeddingSettings(
        openai_key=_require("OPENAI_KEY"),
        openai_base_url=_require("OPENAI_BASE_URL"),
        embedding_model=_require("EMBEDDING_MODEL"),
    )


def load_settings() -> Settings:
    """Читает настройки из переменных окружения (после load_dotenv)."""
    pinecone_env = os.getenv("PINECONE_ENV")
    pinecone_env = pinecone_env.strip() if pinecone_env and pinecone_env.strip() else None

    dim_raw = os.getenv("PINECONE_VECTOR_DIMENSION", "1536")
    try:
        dimension = int(dim_raw)
        if dimension < 1:
            raise ValueError
    except ValueError as exc:
        raise RuntimeError("PINECONE_VECTOR_DIMENSION должен быть целым числом >= 1") from exc

    metric = os.getenv("PINECONE_METRIC", "cosine").strip() or "cosine"

    max_res_raw = os.getenv("SEARCH_MAX_RESULTS") or os.getenv("TOP_K_DEFAULT") or "20"
    try:
        search_max_results = max(1, int(max_res_raw))
    except ValueError as exc:
        raise RuntimeError("SEARCH_MAX_RESULTS / TOP_K_DEFAULT должен быть целым >= 1") from exc

    pool_raw = os.getenv("SEARCH_CANDIDATE_POOL", "50")
    try:
        search_candidate_pool = max(2, int(pool_raw))
    except ValueError as exc:
        raise RuntimeError("SEARCH_CANDIDATE_POOL должен быть целым >= 2") from exc

    min_score_raw = os.getenv("SEARCH_MIN_SCORE", "0.30").strip()
    try:
        search_min_score = float(min_score_raw)
    except ValueError as exc:
        raise RuntimeError("SEARCH_MIN_SCORE должен быть числом (например 0.30)") from exc

    gap_raw = os.getenv("SEARCH_RELATIVE_GAP", "0.035").strip()
    try:
        search_relative_gap = float(gap_raw)
    except ValueError as exc:
        raise RuntimeError("SEARCH_RELATIVE_GAP должен быть числом (например 0.035) или 0") from exc
    if search_relative_gap < 0:
        raise RuntimeError("SEARCH_RELATIVE_GAP не может быть отрицательным")

    emb = load_embedding_settings()
    return Settings(
        openai_key=emb.openai_key,
        openai_base_url=emb.openai_base_url,
        embedding_model=emb.embedding_model,
        pinecone_api_key=_require("PINECONE_API_KEY"),
        pinecone_index_name=_require("PINECONE_INDEX_NAME"),
        top_k_default=search_max_results,
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws").strip(),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1").strip(),
        pinecone_env=pinecone_env,
        pinecone_vector_dimension=dimension,
        pinecone_metric=metric,
        search_min_score=search_min_score,
        search_max_results=search_max_results,
        search_candidate_pool=max(search_candidate_pool, search_max_results),
        search_relative_gap=search_relative_gap,
    )
