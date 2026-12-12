"""Envoie les embeddings JSONL de MinIO dans la collection Qdrant."""

import json
import os
import uuid

from minio import Minio
from qdrant_client import QdrantClient, models



from dotenv import load_dotenv


load_dotenv()

client = Minio(
    os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=False,
)


MINIO_BUCKET = os.getenv("MINIO_BUCKET", "documents-rag")


QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "lois_marocaines")
VECTOR_SIZE = 768
BATCH_SIZE = 64

# Namespace fixe : les mêmes segments gardent le même identifiant Qdrant
# à chaque exécution du script.
POINT_NAMESPACE = uuid.UUID("ed59dfc0-7f7b-4b21-86ec-401fdd5e252a")


def qdrant_point_id(object_name: str, row: dict, line_number: int) -> str:
    segment_id = row.get("segment_id") or f"ligne-{line_number}"
    stable_key = f"{object_name}|{segment_id}"
    return str(uuid.uuid5(POINT_NAMESPACE, stable_key))


def payload_from_row(row: dict, object_name: str, line_number: int) -> dict:
    """Garde le texte et les champs de citation dans le payload Qdrant."""
    payload = {key: value for key, value in row.items() if key != "embedding"}

    # Normalise les noms de champs utiles aux citations, tout en gardant
    # également les champs d'origine (par exemple page ou pages).
    payload["segment_id"] = row.get("segment_id") or f"{object_name}:{line_number}"
    payload["document"] = row.get("document") or object_name.removesuffix(
        ".embeddings.jsonl"
    ) + ".pdf"
    payload["text"] = row.get("text", "")

    article = row.get("article") or row.get("article_title") or row.get("titre_article")
    if article is not None:
        payload["article"] = article

    if "pages" in row and row["pages"] is not None:
        payload["pages"] = row["pages"]
    elif row.get("page") is not None:
        payload["pages"] = [row["page"]]

    if "metadata" not in payload:
        payload["metadata"] = {}
    return payload


def read_embedding_objects(minio_client: Minio):
    for obj in minio_client.list_objects(MINIO_BUCKET, recursive=True):
        if not obj.object_name.endswith(".embeddings.jsonl"):
            continue

        response = minio_client.get_object(MINIO_BUCKET, obj.object_name)
        try:
            for line_number, raw_line in enumerate(response.read().decode("utf-8").splitlines(), start=1):
                if raw_line.strip():
                    yield obj.object_name, line_number, json.loads(raw_line)
        finally:
            response.close()
            response.release_conn()


def main() -> None:
    minio_client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )
    qdrant_client = QdrantClient(url=QDRANT_URL, timeout=30)

    if not minio_client.bucket_exists(MINIO_BUCKET):
        raise SystemExit(f"Bucket MinIO introuvable : {MINIO_BUCKET}")
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        raise SystemExit(
            f"Collection Qdrant introuvable : {COLLECTION_NAME}. "
            "Crée-la d'abord avec creer_collection_qdrant.py."
        )

    collection = qdrant_client.get_collection(COLLECTION_NAME)
    vectors_config = collection.config.params.vectors
    if isinstance(vectors_config, dict):
        vector_size = next(iter(vectors_config.values())).size
    else:
        vector_size = vectors_config.size
    if vector_size != VECTOR_SIZE:
        raise SystemExit(
            f"Dimension incorrecte dans Qdrant : {vector_size}; attendu : {VECTOR_SIZE}."
        )

    batch = []
    total = 0
    files = set()

    for object_name, line_number, row in read_embedding_objects(minio_client):
        vector = row.get("embedding")
        if not isinstance(vector, list) or len(vector) != VECTOR_SIZE:
            raise ValueError(
                f"Vecteur absent ou de mauvaise dimension dans "
                f"{object_name}, ligne {line_number}."
            )
        if not row.get("text", "").strip():
            raise ValueError(f"Texte absent dans {object_name}, ligne {line_number}.")

        point = models.PointStruct(
            id=qdrant_point_id(object_name, row, line_number),
            vector=vector,
            payload=payload_from_row(row, object_name, line_number),
        )
        batch.append(point)
        files.add(object_name)

        if len(batch) >= BATCH_SIZE:
            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch,
                wait=True,
            )
            total += len(batch)
            print(f"Segments indexés : {total}")
            batch.clear()

    if batch:
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True,
        )
        total += len(batch)

    if not files:
        raise SystemExit(
            f"Aucun fichier .embeddings.jsonl trouvé dans {MINIO_BUCKET}."
        )

    info = qdrant_client.get_collection(COLLECTION_NAME)
    print("\nIndexation terminée.")
    print(f"Fichiers traités : {len(files)}")
    print(f"Segments envoyés pendant cette exécution : {total}")
    print(f"Points actuellement dans la collection : {info.points_count}")
    print(f"Collection : {COLLECTION_NAME}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Échec de l'indexation. Vérifiez que MinIO et Qdrant sont démarrés, "
            "et que leurs adresses sont correctes.\n"
            f"Détail : {exc}"
        )
