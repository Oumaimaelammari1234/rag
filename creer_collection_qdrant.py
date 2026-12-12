"""Crée (ou vérifie) la collection Qdrant destinée aux lois marocaines."""

from qdrant_client import QdrantClient, models


QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION_NAME = "lois_marocaines"
VECTOR_SIZE = 768  # Dimension affichée par multilingual-e5-base


def main() -> None:
    client = QdrantClient(url=QDRANT_URL, timeout=10)

    # Vérifie que Qdrant répond avant de créer la collection.
    client.get_collections()

    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        print(f"La collection '{COLLECTION_NAME}' existe déjà.")
        print(f"Configuration des vecteurs : {info.config.params.vectors}")
        print("Aucune donnée n'a été supprimée ou modifiée.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )

    info = client.get_collection(COLLECTION_NAME)
    print(f"Collection créée : {COLLECTION_NAME}")
    print(f"Dimension des vecteurs : {VECTOR_SIZE}")
    print("Distance : cosinus")
    print(f"État Qdrant : {info.status}")
    print(f"Tableau de bord : {QDRANT_URL}/dashboard")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Impossible de créer/vérifier la collection. "
            "Vérifiez que le conteneur Qdrant est démarré et écoute sur le port 6333.\n"
            f"Détail : {exc}"
        )