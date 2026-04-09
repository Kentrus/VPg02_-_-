"""
Клиент для получения эмбеддингов текста через OpenAI-совместимый Embedding API.
Провайдер задаётся через base_url и ключ в настройках — бизнес-логика не привязана к одному хосту.
"""
from __future__ import annotations

from openai import OpenAI

from config import EmbeddingSettings, Settings


class EmbeddingClient:
    """Обёртка над embeddings API: модель и endpoint берутся из конфигурации."""

    def __init__(self, settings: EmbeddingSettings | Settings) -> None:
        """
        Args:
            settings: Настройки с ключом, base_url и именем модели эмбеддингов.
        """
        self._model = settings.embedding_model
        self._client = OpenAI(
            api_key=settings.openai_key,
            base_url=settings.openai_base_url,
        )

    @property
    def model(self) -> str:
        """Имя модели эмбеддингов из конфигурации."""
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """
        Возвращает embedding-вектор для одной непустой строки.

        Args:
            text: Входной текст.

        Returns:
            Список чисел — координаты вектора.

        Raises:
            ValueError: Если строка пустая.
        """
        stripped = text.strip()
        if not stripped:
            raise ValueError("Текст для эмбеддинга не должен быть пустым")

        response = self._client.embeddings.create(
            model=self._model,
            input=stripped,
        )
        return list(response.data[0].embedding)

    def embedding_dimension(self, text: str | None = None) -> int:
        """
        Длина вектора эмбеддинга для проверки модели.

        Args:
            text: Если передан — размерность по фактическому ответу API;
                иначе используется короткая служебная строка.

        Returns:
            Число измерений вектора.
        """
        sample = text if text is not None else "dimension probe"
        return len(self.embed_text(sample))
