"""
Демонстрационный сценарий ДЗ: настройки → эмбеддинги → Pinecone → загрузка → поиск → статистика.
Запуск: из корня проекта `python demo.py` (нужен заполненный .env).
"""
from __future__ import annotations

import os
import sys
from openai import APIConnectionError, APIError, AuthenticationError
from pinecone.exceptions import PineconeException

from config import load_settings
from corpus import corpus_topic, get_corpus
from embeddings import EmbeddingClient
from pine import PineconeClient, VectorRecord
from pine_search import print_search_results, semantic_search


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def main() -> int:
    try:
        settings = load_settings()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1

    print("Загрузка настроек: OK")

    embedder = EmbeddingClient(settings)
    print("Embedding API: клиент создан.")

    pine = PineconeClient(settings)
    try:
        pine.connect()
    except PineconeException as err:
        print(f"Pinecone: ошибка подключения: {err}", file=sys.stderr)
        return 1
    print("Pinecone: подключение к control plane — OK")

    existed = settings.pinecone_index_name in pine.list_index_names()
    try:
        pine.ensure_index_exists()
    except PineconeException as err:
        print(f"Pinecone: не удалось создать/дождаться индекса: {err}", file=sys.stderr)
        return 1
    print(
        "Pinecone: индекс "
        f"«{settings.pinecone_index_name}» — "
        f"{'уже существовал' if existed else 'создан (serverless)'}"
    )

    pine.attach_index()

    probe = "Проверочная строка для измерения размерности вектора."
    try:
        dim = len(embedder.embed_text(probe))
    except (AuthenticationError, APIConnectionError, APIError) as err:
        print(f"Embedding API: ошибка: {err}", file=sys.stderr)
        return 1
    print(f"Embedding API: тестовый запрос OK, длина вектора = {dim}")
    if dim != settings.pinecone_vector_dimension:
        print(
            f"Внимание: PINECONE_VECTOR_DIMENSION={settings.pinecone_vector_dimension}, "
            f"а модель вернула {dim}. При ошибках upsert обновите переменную в .env."
        )

    items = get_corpus()
    topic = corpus_topic()
    print(f"\nКорпус: тема «{topic}», записей: {len(items)}")

    batch: list[VectorRecord] = []
    total_upserted = 0
    for it in items:
        vec = embedder.embed_text(it.text)
        batch.append(
            {
                "id": it.id,
                "values": vec,
                "metadata": {
                    "text": it.text,
                    "category": it.category,
                    "topic": topic,
                },
            }
        )
        if len(batch) >= 10:
            resp = pine.upsert(vectors=batch, namespace=None)
            total_upserted += int(getattr(resp, "upserted_count", len(batch)))
            batch.clear()
    if batch:
        resp = pine.upsert(vectors=batch, namespace=None)
        total_upserted += int(getattr(resp, "upserted_count", len(batch)))

    print(f"Записано векторов (upsert): {total_upserted}")

    sample_id = items[0].id
    fetched = pine.fetch(ids=[sample_id])
    print(f"\nFetch по id={sample_id!r}: ключи {list(fetched.keys())}")
    if sample_id in fetched and "metadata" in fetched[sample_id]:
        print(f"  metadata.category = {fetched[sample_id]['metadata'].get('category')!r}")

    queries = [
        "Японский десерт из рисового теста с мороженым",
        "Что подают с карамелизированной корочкой и ванилью",
        "Слоёный мёд и орехи на Востоке",
        "Плотное шоколадное печенье с орехами",
        "Освежающий лимонный десерт без молока",
    ]
    print(
        f"\nСемантический поиск: {len(queries)} запросов "
        f"(min score {settings.search_min_score}, отрыв от лучшего {settings.search_relative_gap}, "
        f"до {settings.search_max_results} строк)",
    )

    for q in queries:
        try:
            hits = semantic_search(embedder, pine, settings, q)
        except (APIError, APIConnectionError) as err:
            print(f"Ошибка при запросе «{q}»: {err}", file=sys.stderr)
            return 1
        print_search_results(q, hits)

    try:
        hits_filtered = semantic_search(
            embedder,
            pine,
            settings,
            "что-то сливочное с кофе или какао",
            metadata_filter={"category": {"$eq": "итальянское"}},
        )
    except (APIError, APIConnectionError) as err:
        print(f"Ошибка при запросе с фильтром: {err}", file=sys.stderr)
        return 1
    print_search_results(
        'Дополнительно: фильтр metadata category = «итальянское»',
        hits_filtered,
    )

    stats = pine.describe_index_stats()
    total_vc = getattr(stats, "total_vector_count", None)
    ns = getattr(stats, "namespaces", None)
    print("\n--- Статистика индекса ---")
    print(f"  total_vector_count: {total_vc}")
    if ns:
        print(f"  namespaces: {list(ns.keys())}")

    if _truthy_env("DEMO_CLEAR_VECTORS"):
        pine.clear_index(namespace=None)
        print("\nDEMO_CLEAR_VECTORS=1: все векторы в default namespace удалены.")
    else:
        print("\nОчистка не выполнялась (задайте DEMO_CLEAR_VECTORS=1 в .env, если нужно удалить векторы).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
