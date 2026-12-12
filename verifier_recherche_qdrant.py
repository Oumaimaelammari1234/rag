"""Vérifie le nombre de points et lance une recherche sémantique d'essai."""

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION_NAME = "lois_marocaines"
MODEL_NAME = "intfloat/multilingual-e5-base"
VECTOR_SIZE = 768
TOP_K = 5

# L'article 184 du Code du travail marocain traite de la durée normale du travail.
QUESTION = (
    "Quelle est la durée normale de travail hebdomadaire dans les activités "
    "non agricoles au Maroc ?"
)


def main() -> None:
    client = QdrantClient(url=QDRANT_URL, timeout=30)
    if not client.collection_exists(COLLECTION_NAME):
        raise SystemExit(
            f"Collection introuvable : {COLLECTION_NAME}. "
            "Vérifiez le nom de la collection et démarrez Qdrant."
        )

    info = client.get_collection(COLLECTION_NAME)
    point_count = info.points_count or 0
    print(f"Collection : {COLLECTION_NAME}")
    print(f"Points enregistrés : {point_count}")
    if point_count != 706:
        print("Remarque : le total diffère des 706 segments précédemment indexés.")

    print(f"\nQuestion d'essai : {QUESTION}")
    model = SentenceTransformer(MODEL_NAME)
    vector = model.encode(
        "query: " + QUESTION,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()
    if len(vector) != VECTOR_SIZE:
        raise SystemExit(
            f"Dimension du vecteur de question incorrecte : {len(vector)} "
            f"(attendu : {VECTOR_SIZE})."
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=TOP_K,
        with_payload=True,
    )

    if not response.points:
        print("Aucun résultat : la collection est vide ou la recherche a échoué.")
        return

    print(f"\nTop {len(response.points)} résultats :")
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        article = payload.get("article") or payload.get("article_title") or "Article non indiqué"
        pages = payload.get("pages") or payload.get("page") or "Page non indiquée"
        document = payload.get("document", "Document non indiqué")
        text = " ".join(str(payload.get("text", "")).split())
        snippet = text[:500] + ("…" if len(text) > 500 else "")

        print(f"\n{rank}. Score : {point.score:.4f}")
        print(f"   Document : {document}")
        print(f"   Article : {article}")
        print(f"   Page(s) : {pages}")
        print(f"   Extrait : {snippet}")

    print("\nVérifiez que les premiers résultats concernent bien la question.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Échec de la vérification. Confirmez que Qdrant est démarré et que "
            "sentence-transformers et qdrant-client sont installés.\n"
            f"Détail : {exc}"
        )
