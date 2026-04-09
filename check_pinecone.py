"""
Быстрая проверка Pinecone: список индексов и статистика выбранного индекса.
Создание индекса не выполняется — индекс должен существовать или его создаст demo.py.
"""
from __future__ import annotations

from pinecone.exceptions import PineconeException

from config import load_settings
from pine import PineconeClient


def main() -> int:
    try:
        settings = load_settings()
    except RuntimeError as err:
        print(err)
        return 1

    client = PineconeClient(settings)
    try:
        client.connect()
    except PineconeException as err:
        print(f"Ошибка подключения к Pinecone: {err}")
        return 1

    print("Подключение к Pinecone: OK")
    names = client.list_index_names()
    print(f"Доступные индексы ({len(names)}): {names}")

    idx_name = settings.pinecone_index_name
    if idx_name not in names:
        print(
            f"Индекс «{idx_name}» не найден. Создайте его в консоли Pinecone "
            "или запустите demo.py (он вызовет ensure_index_exists)."
        )
        return 0

    client.attach_index()
    stats = client.describe_index_stats()
    total = getattr(stats, "total_vector_count", None)
    dim = getattr(stats, "dimension", None)
    print(f"Индекс «{idx_name}»: векторов ≈ {total}, размерность = {dim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
