from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://127.0.0.1:6333")

client.create_payload_index(
    collection_name="lois_marocaines",
    field_name="text",
    field_schema=models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        scoring=True,
    ),
    wait=True,
)

print("Index BM25 créé sur le champ text.")