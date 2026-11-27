from qdrant_client import QdrantClient

COLLECTION_NAME = "rasputin"

client = QdrantClient(
    host="localhost",
    port=6333
)

points, _ = client.scroll(
    collection_name=COLLECTION_NAME,
    limit=5,
    with_payload=True,
    with_vectors=False
)

print(f"Найдено: {len(points)} точек\n")

for p in points:
    print("=" * 80)
    print("ID:", p.id)

    payload = p.payload

    print("Источник:", payload.get("source_title") or payload.get("source_file"))
    print("Тип:", payload.get("type"), payload.get("subtype"))
    print("Наблюдатель:", payload.get("observer"))

    print("Текст:")
    print(payload.get("chunk_text", "")[:500])
    print()