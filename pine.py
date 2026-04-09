"""
Класс-клиент Pinecone: индекс, upsert, fetch, query, удаление, статистика.
Формат вектора: id (str), values (list[float]), metadata (dict, опционально).
"""
from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from pinecone import Pinecone, ServerlessSpec

from config import Settings


class VectorRecord(TypedDict):
    """Запись для upsert в формате, ожидаемом Pinecone."""

    id: str
    values: list[float]
    metadata: NotRequired[dict[str, Any]]


class PineconeClient:
    """Обёртка над официальным SDK Pinecone с методами из учебного ТЗ."""

    def __init__(self, settings: Settings) -> None:
        """
        Args:
            settings: Полные настройки (ключ, имя индекса, регион serverless и т.д.).
        """
        self._settings = settings
        self._pc: Pinecone | None = None
        self._index: Any = None

    def _require_client(self) -> Pinecone:
        if self._pc is None:
            raise RuntimeError("Сначала вызовите connect().")
        return self._pc

    def _require_index(self) -> Any:
        if self._index is None:
            raise RuntimeError("Сначала вызовите attach_index() после ensure_index_exists() при необходимости.")
        return self._index

    def connect(self) -> None:
        """
        Подключается к Pinecone по API-ключу из настроек (control plane).

        Входы: нет (берётся PINECONE_API_KEY и прочее из Settings).
        Выходы: нет; инициализирует внутренний клиент SDK.

        Поле PINECONE_ENV в настройках зарезервировано под legacy/урок;
        для serverless-индекса используются PINECONE_CLOUD и PINECONE_REGION.
        """
        self._pc = Pinecone(api_key=self._settings.pinecone_api_key)

    def list_index_names(self) -> list[str]:
        """
        Возвращает список имён индексов в проекте.

        Входы: нет.
        Выходы: список строк — имена индексов.
        """
        pc = self._require_client()
        return list(pc.list_indexes().names())

    def ensure_index_exists(self, timeout: int | None = 300) -> None:
        """
        Создаёт serverless-индекс с именем из настроек, если его ещё нет.

        Входы:
            timeout: секунд ожидания готовности индекса (None — ждать без лимита).

        Выходы: нет.
        """
        pc = self._require_client()
        name = self._settings.pinecone_index_name
        if pc.has_index(name):
            return
        pc.create_index(
            name=name,
            dimension=self._settings.pinecone_vector_dimension,
            metric=self._settings.pinecone_metric,
            spec=ServerlessSpec(
                cloud=self._settings.pinecone_cloud,
                region=self._settings.pinecone_region,
            ),
            timeout=timeout,
        )

    def attach_index(self) -> None:
        """
        Подключается к индексу по имени из настроек (операции upsert/query/...).

        Входы: нет.
        Выходы: нет; сохраняет дескриптор индекса SDK.
        """
        pc = self._require_client()
        self._index = pc.Index(self._settings.pinecone_index_name)

    def upsert(
        self,
        vectors: list[VectorRecord] | list[dict[str, Any]],
        namespace: str | None = None,
    ) -> Any:
        """
        Записывает или обновляет векторы (upsert).

        Входы:
            vectors: список словарей с ключами id, values и опционально metadata.
            namespace: необязательный namespace Pinecone.

        Выходы: объект ответа SDK (в т.ч. число upsert-записей).
        """
        idx = self._require_index()
        return idx.upsert(vectors=vectors, namespace=namespace, show_progress=False)

    def fetch(
        self,
        ids: list[str],
        namespace: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Читает векторы по идентификаторам.

        Входы:
            ids: список ID.
            namespace: необязательный namespace.

        Выходы: словарь id -> {"values": ..., "metadata": ...} (если есть в ответе).
        """
        idx = self._require_index()
        response = idx.fetch(ids=ids, namespace=namespace)
        out: dict[str, dict[str, Any]] = {}
        for vid, vec in response.vectors.items():
            item: dict[str, Any] = {}
            if vec.values is not None:
                item["values"] = list(vec.values)
            if vec.metadata is not None:
                item["metadata"] = dict(vec.metadata)
            out[vid] = item
        return out

    def query(
        self,
        vector: list[float],
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
        namespace: str | None = None,
        include_metadata: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Поиск ближайших векторов по смыслу (dense query).

        Входы:
            vector: embedding запроса той же размерности, что и индекс.
            top_k: сколько результатов вернуть.
            metadata_filter: опциональный фильтр по metadata Pinecone.
            namespace: необязательный namespace.
            include_metadata: включать ли metadata в ответ.

        Выходы: список словарей с ключами id, score, metadata (если есть).
        """
        idx = self._require_index()
        response = idx.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            filter=metadata_filter,
            include_metadata=include_metadata,
            include_values=False,
        )
        matches: list[dict[str, Any]] = []
        for m in response.matches:
            row: dict[str, Any] = {"id": m.id, "score": float(m.score)}
            if m.metadata is not None:
                row["metadata"] = dict(m.metadata)
            matches.append(row)
        return matches

    def delete_by_ids(self, ids: list[str], namespace: str | None = None) -> dict[str, Any] | None:
        """
        Удаляет векторы с указанными ID.

        Входы:
            ids: список ID.
            namespace: необязательный namespace.

        Выходы: ответ SDK (обычно пустой dict при успехе).
        """
        idx = self._require_index()
        return idx.delete(ids=ids, namespace=namespace)

    def clear_index(self, namespace: str | None = None) -> dict[str, Any] | None:
        """
        Удаляет все векторы в namespace (очистка индекса / «с нуля»).

        Входы:
            namespace: если None — очищается default namespace "".

        Выходы: ответ SDK.
        """
        idx = self._require_index()
        return idx.delete(delete_all=True, namespace=namespace)

    def describe_index_stats(self) -> Any:
        """
        Статистика индекса (число векторов, размерность, namespaces).

        Входы: нет.
        Выходы: объект DescribeIndexStatsResponse SDK.
        """
        idx = self._require_index()
        return idx.describe_index_stats()
