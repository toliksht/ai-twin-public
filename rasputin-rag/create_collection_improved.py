"""Пересоздать коллекцию rasputin и загрузить в нее карточки RAG.

Берет только datasets/books/rasputin/rag/cards/*.jsonl, кроме rejects.jsonl.
В вектор и в ответ идет текст карточки. Сырые чанки книг сюда не попадают.

    python rasputin-rag/create_collection_improved.py
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "datasets" / "books" / "rasputin" / "rag" / "cards"
COLLECTION = "rasputin"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
VECTOR_SIZE = 768
BATCH = 64


def card_files() -> list[Path]:
    if not CARDS.exists():
        return []
    return sorted(
        path
        for path in CARDS.glob("*.jsonl")
        if path.name != "rejects.jsonl" and path.stat().st_size > 0
    )


def point_id(row: dict) -> str:
    key = "|".join(
        [
            str(row.get("book_id", "")),
            str(row.get("type", "")),
            str(row.get("subtype", "")),
            " ".join(str(row.get("evidence_quote", "")).lower().split()),
        ]
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def read_cards(files: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in files:
        print(path.name)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("chunk_text") or "").strip()
            if len(text.split()) < 20:
                continue
            row["chunk_text"] = text
            rows.append(row)
    return rows


def main() -> None:
    files = card_files()
    if not files:
        raise SystemExit(f"Нет карточек в {CARDS}. Сначала compile.py")

    rows = read_cards(files)
    if not rows:
        raise SystemExit("Карточки пустые.")

    client = QdrantClient(host="localhost", port=6333)
    print("Загрузка модели эмбеддингов...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    print(f"Удаляю коллекцию {COLLECTION}")
    try:
        client.delete_collection(COLLECTION)
    except Exception as exc:
        if "not found" not in str(exc).lower() and "404" not in str(exc):
            raise
        print("Коллекции не было")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print("Коллекция создана.")

    loaded = 0
    for start in range(0, len(rows), BATCH):
        batch_rows = rows[start : start + BATCH]
        vectors = model.encode(
            [row["chunk_text"] for row in batch_rows],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = []
        for row, vector in zip(batch_rows, vectors):
            points.append(
                PointStruct(
                    id=point_id(row),
                    vector=vector.tolist(),
                    payload={
                        "chunk_text": row["chunk_text"],
                        "source_file": row.get("source_file", ""),
                        "book_id": row.get("book_id", ""),
                        "source_kind": row.get("source_kind", ""),
                        "source_title": row.get("source_title", ""),
                        "narrator": row.get("narrator", ""),
                        "type": row.get("type", ""),
                        "subtype": row.get("subtype", ""),
                        "observer": row.get("observer", ""),
                        "importance": row.get("importance", ""),
                        "evidence_quote": row.get("evidence_quote", ""),
                        "description": row.get("description", ""),
                    },
                )
            )
        client.upsert(collection_name=COLLECTION, points=points, wait=True)
        loaded += len(points)
        print(f"Загружено: {loaded}")

    info = client.get_collection(COLLECTION)
    print(f"Карточек из файлов: {loaded}")
    print(f"Точек в коллекции: {info.points_count}")


if __name__ == "__main__":
    main()
