from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "rasputin"

client = QdrantClient(
    host="localhost",
    port=6333,
)

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)

query = "Почему Распутина считали таинственным человеком?"

query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

response = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=5,
)

results = response.points

for i, hit in enumerate(results, start=1):

    payload = hit.payload

    print("\n" + "=" * 100)
    print(f"TOP {i}")
    print(f"SCORE      : {hit.score:.4f}")
    print(f"SOURCE     : {payload.get('source_title') or payload.get('source_file')}")
    print(f"TYPE       : {payload.get('type')}/{payload.get('subtype')}")
    print(f"OBSERVER   : {payload.get('observer')}")

    print("\nTEXT:")
    print(payload.get("chunk_text", "")[:1000])
    print()