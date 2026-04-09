"""
Семантический поиск по уже заполненному индексу Pinecone.
Текст запроса → Embedding API → вектор → query в Pinecone.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

from openai import APIConnectionError, APIError
from pinecone.exceptions import PineconeException

from config import Settings, load_settings
from embeddings import EmbeddingClient
from pine import PineconeClient


def semantic_search(
    embedder: EmbeddingClient,
    pine: PineconeClient,
    settings: Settings,
    query: str,
    max_results: int | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Текст запроса → embedding → запрос в Pinecone с увеличенным top_k,
    затем: минимальный score, отрыв от лучшего (SEARCH_RELATIVE_GAP), лимит строк.

    Так отсекается «хвост» с похожими, но менее релевантными десертами при том же запросе.
    """
    cap = max_results if max_results is not None else settings.search_max_results
    cap = max(1, cap)
    fetch = max(settings.search_candidate_pool, cap, 2)
    fetch = min(fetch, 100)

    qvec = embedder.embed_text(query)
    raw = pine.query(
        vector=qvec,
        top_k=fetch,
        metadata_filter=metadata_filter,
        include_metadata=True,
    )

    ranked = sorted(raw, key=lambda h: float(h["score"]), reverse=True)
    min_s = settings.search_min_score
    if min_s <= 0:
        after_min = ranked
    else:
        after_min = [h for h in ranked if float(h["score"]) >= min_s]

    gap = settings.search_relative_gap
    if gap > 0 and after_min:
        best = float(after_min[0]["score"])
        floor_score = best - gap
        after_gap = [h for h in after_min if float(h["score"]) >= floor_score]
        out = after_gap if after_gap else after_min[:1]
    else:
        out = after_min

    out = out[:cap]

    if not out and raw and min_s > 0:
        best = float(ranked[0]["score"])
        print(
            f"(Ни один результат не прошёл порог SEARCH_MIN_SCORE={min_s}; "
            f"лучший из кандидатов score={best:.4f}. Понизьте порог в .env при необходимости.)",
            file=sys.stderr,
            flush=True,
        )

    return out


def print_search_results(title: str, hits: list[dict[str, Any]]) -> None:
    """Человекочитаемый вывод совпадений в консоль."""
    print(f"\n--- {title} ---")
    if not hits:
        print("(нет совпадений)")
        return
    print(
        "  [score при metric=cosine: чем выше, тем ближе вектор запроса к вектору строки в индексе]",
        flush=True,
    )
    for i, h in enumerate(hits, start=1):
        mid = h.get("id")
        score = h.get("score")
        meta = h.get("metadata") or {}
        text = meta.get("text", "")
        cat = meta.get("category", "")
        preview = (text[:160] + "…") if len(text) > 160 else text
        print(f"  {i}. id={mid!r}  score={score:.4f}  category={cat!r}")
        if preview:
            print(f"      text: {preview}")

    categories = {
        (h.get("metadata") or {}).get("category")
        for h in hits
        if (h.get("metadata") or {}).get("category")
    }
    if len(categories) > 1:
        print(
            "\n  Подсказка: векторы не знают границ стран — только сходство текстов. "
            "Нужна строго одна рубрика — флаг --category (см. README) или уменьшите SEARCH_RELATIVE_GAP в .env.",
            flush=True,
        )


def _connect_clients(settings: Settings) -> tuple[EmbeddingClient, PineconeClient]:
    embedder = EmbeddingClient(settings)
    pine = PineconeClient(settings)
    pine.connect()
    pine.attach_index()
    return embedder, pine


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Семантический поиск по индексу (данные должны быть загружены, например через demo.py).",
    )
    parser.add_argument(
        "query_text",
        nargs="*",
        help='Текст запроса в командной строке (удобно в кавычках). Без аргументов — ввод после строки "> ".',
    )
    parser.add_argument(
        "-k",
        "--max-results",
        type=int,
        default=None,
        dest="max_results",
        metavar="N",
        help="Максимум строк в ответе после отсечения по score (по умолчанию SEARCH_MAX_RESULTS из .env).",
    )
    parser.add_argument(
        "--category",
        metavar="ЗНАЧЕНИЕ",
        help="Опционально: фильтр metadata category (точное совпадение).",
    )
    args = parser.parse_args()

    cmdline_query = " ".join(args.query_text).strip()

    try:
        settings = load_settings()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1

    flt: dict[str, Any] | None = None
    if args.category:
        flt = {"category": {"$eq": args.category}}

    def run_one_query(raw: str) -> None:
        cap = args.max_results if args.max_results is not None else settings.search_max_results
        print("Ищу по смыслу…", flush=True)
        try:
            hits = semantic_search(
                embedder,
                pine,
                settings,
                raw,
                max_results=args.max_results,
                metadata_filter=flt,
            )
        except (APIError, APIConnectionError) as err:
            print(f"Embedding API: {err}", file=sys.stderr)
            return
        min_s = settings.search_min_score
        gap = settings.search_relative_gap
        parts = []
        if min_s > 0:
            parts.append(f"score ≥ {min_s}")
        else:
            parts.append("без нижнего порога по score")
        if gap > 0:
            parts.append(f"и не ниже лучшего на {gap} (SEARCH_RELATIVE_GAP)")
        print(
            f"  [отбор: {', '.join(parts)}, не больше {cap} строк; в выдаче: {len(hits)}]",
            flush=True,
        )
        print_search_results(raw, hits)

    # Режим «один запрос из аргументов» — как раньше, потом выход
    if cmdline_query:
        print("Подключаюсь к Pinecone и Embedding API…", flush=True)
        try:
            embedder, pine = _connect_clients(settings)
        except PineconeException as err:
            print(f"Pinecone: {err}", file=sys.stderr)
            return 1
        run_one_query(cmdline_query)
        return 0

    # Ввод из pipe — один раз, без цикла
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if not raw:
            print("\nКак пользоваться:", flush=True)
            print('  python pine_search.py "ваш запрос в кавычках"', flush=True)
            print("  или: python pine_search.py  — интерактивно, много запросов подряд", flush=True)
            parser.print_help()
            return 1
        print("Подключаюсь к Pinecone и Embedding API…", flush=True)
        try:
            embedder, pine = _connect_clients(settings)
        except PineconeException as err:
            print(f"Pinecone: {err}", file=sys.stderr)
            return 1
        run_one_query(raw)
        return 0

    # Интерактив: одно подключение, много запросов
    print(
        "Семантический поиск (Pinecone). Если индекс пустой — сначала: python demo.py\n"
        "Подключаюсь к API (один раз)…",
        flush=True,
    )
    try:
        embedder, pine = _connect_clients(settings)
    except PineconeException as err:
        print(f"Pinecone: {err}", file=sys.stderr)
        return 1

    print(
        "Готово. Пишите запросы строка за строкой.\n"
        "  Выход: пустой Enter, или quit / exit / q\n",
        flush=True,
    )

    while True:
        try:
            raw = input("> ").strip()
        except EOFError:
            print("\nВыход.", flush=True)
            break
        except KeyboardInterrupt:
            print("\nВыход.", flush=True)
            break

        if not raw or raw.lower() in ("quit", "exit", "q"):
            print("Пока.", flush=True)
            break

        run_one_query(raw)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
