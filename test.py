"""
Тестовый запуск: одна строка текста → embedding → вывод длины вектора в консоль.
Требует заполненного .env (см. .env.example).
"""
from __future__ import annotations

from openai import APIError, APIConnectionError, AuthenticationError

from config import load_embedding_settings
from embeddings import EmbeddingClient


def main() -> int:
    try:
        settings = load_embedding_settings()
    except RuntimeError as err:
        print(err)
        return 1

    text = "Проверка Embedding API: короткая тестовая фраза для домашнего задания."

    print("Подключение к Embedding API...")
    client = EmbeddingClient(settings)
    print(f"Модель: {client.model}")

    try:
        vector = client.embed_text(text)
    except AuthenticationError as err:
        print(f"Ошибка аутентификации (проверьте OPENAI_KEY): {err}")
        return 1
    except APIConnectionError as err:
        print(f"Нет соединения с API (проверьте OPENAI_BASE_URL и сеть): {err}")
        return 1
    except APIError as err:
        print(f"Ошибка Embedding API: {err}")
        return 1
    except Exception as err:  # noqa: BLE001 — верхний уровень CLI
        print(f"Неожиданная ошибка: {err}")
        return 1

    dim = len(vector)
    print("Успешно: получен embedding-вектор.")
    print(f"Длина вектора (размерность): {dim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
