# check_collection.py

from qdrant_client import QdrantClient

client = QdrantClient("localhost", port=6333)

info = client.get_collection("rasputin")

print(info)