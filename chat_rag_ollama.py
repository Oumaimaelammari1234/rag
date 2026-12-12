"""Relie la recherche Qdrant au LLM local Ollama pour un test RAG."""

import json
import urllib.error
import urllib.request

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION_NAME = "lois_marocaines"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
VECTOR_SIZE = 768
TOP_K = 5

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:0.6b"


def rechercher_passages(question: str, encodeur: SentenceTransformer) -> list:
    """Encode la question puis récupère les passages les plus proches."""
    vecteur = encodeur.encode(
        "query: " + question,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    if len(vecteur) != VECTOR_SIZE:
        raise ValueError(
            f"Dimension de la question incorrecte : {len(vecteur)} "
            f"(attendu : {VECTOR_SIZE})."
        )

    resultat = QdrantClient(url=QDRANT_URL, timeout=30).query_points(
        collection_name=COLLECTION_NAME,
        query=vecteur,
        limit=TOP_K,
        with_payload=True,
    )
    return resultat.points


def preparer_contexte(points: list) -> tuple[str, list[dict]]:
    """Crée les extraits transmis au LLM et les références à afficher."""
    blocs = []
    sources = []

    for numero, point in enumerate(points, start=1):
        payload = point.payload or {}
        texte = payload.get("text", "")
        if not texte:
            continue

        document = payload.get("document", "Document non indiqué")
        article = (
            payload.get("article")
            or payload.get("article_title")
            or payload.get("titre_article")
            or "Article non indiqué"
        )
        pages = payload.get("pages") or payload.get("page") or "Page non indiquée"
        if isinstance(pages, list):
            pages_affichees = ", ".join(str(page) for page in pages)
        else:
            pages_affichees = str(pages)

        source_id = f"S{numero}"
        blocs.append(
            f"[{source_id}]\n"
            f"Document : {document}\n"
            f"Article : {article}\n"
            f"Page(s) : {pages_affichees}\n"
            f"Texte : {texte}"
        )
        sources.append(
            {
                "id": source_id,
                "document": document,
                "article": article,
                "pages": pages_affichees,
                "score": point.score,
                "extrait": texte,
            }
        )

    return "\n\n".join(blocs), sources


def demander_a_ollama(question: str, contexte: str) -> str:
    """Envoie question et contexte à l'API locale Ollama."""
    systeme = (
        "Tu es un assistant de recherche juridique sur le droit marocain du travail. "
        "Réponds en français, clairement et brièvement, uniquement à partir des extraits "
        "fournis. N'ajoute aucune règle issue de tes connaissances générales. "
        "Pour chaque affirmation juridique, cite le ou les identifiants de source exacts "
        "entre crochets, par exemple [S1]. Si les extraits ne permettent pas de répondre, "
        "dis clairement que le corpus ne contient pas assez d'information. "
        "Ne fabrique jamais de numéro d'article, de page ou de source."
    )
    utilisateur = (
        f"Question : {question}\n\n"
        f"Extraits retrouvés dans le corpus :\n{contexte}\n\n"
        "Réponds à la question en utilisant ces extraits et leurs identifiants de source."
    )

    donnees = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": systeme},
                {"role": "user", "content": utilisateur},
            ],
            "stream": False,
            "think": False,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    requete = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=donnees,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(requete, timeout=300) as reponse:
        resultat = json.loads(reponse.read().decode("utf-8"))

    return resultat["message"]["content"].strip()


def main() -> None:
    question = input("Pose ta question juridique : ").strip()
    if not question:
        raise SystemExit("La question ne peut pas être vide.")

    print(f"Chargement de l'encodeur {EMBEDDING_MODEL}…")
    encodeur = SentenceTransformer(EMBEDDING_MODEL)

    print("Recherche des passages dans Qdrant…")
    points = rechercher_passages(question, encodeur)
    if not points:
        print("Aucun passage retrouvé dans le corpus.")
        return

    contexte, sources = preparer_contexte(points)
    if not contexte:
        print("Les résultats Qdrant ne contiennent pas de texte exploitable.")
        return

    print(f"Envoi de {len(sources)} passage(s) à Ollama ({OLLAMA_MODEL})…")
    try:
        reponse = demander_a_ollama(question, contexte)
    except urllib.error.URLError as exc:
        raise SystemExit(
            "Impossible de joindre Ollama sur http://127.0.0.1:11434. "
            "Vérifie qu'Ollama est ouvert et que le modèle qwen3:0.6b est installé.\n"
            f"Détail : {exc}"
        )

    print("\nRéponse :\n")
    print(reponse)
    print("\nPassages transmis comme sources :")
    for source in sources:
        print(
            f"[{source['id']}] {source['document']} — {source['article']} — "
            f"page(s) {source['pages']} (score {source['score']:.4f})"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Échec du test RAG. Vérifie que Qdrant est démarré, que la collection "
            f"'{COLLECTION_NAME}' existe et que les dépendances Python sont installées.\n"
            f"Détail : {exc}"
        )
