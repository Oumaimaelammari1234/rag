"""Relie la recherche hybride Qdrant au LLM local Ollama pour un test RAG."""
import os
import json
import urllib.error
import urllib.request

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "lois_marocaines"

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
VECTOR_SIZE = 768

# Nombre de passages que l’on transmettra ensuite à Ollama.
TOP_K = 5

# Nombre de candidats recherchés par chaque méthode avant fusion.
CANDIDATS_PAR_RECHERCHE = 20


QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL",
    "http://127.0.0.1:11434/api/chat",
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:0.6b")


def rechercher_passages(question: str, encodeur: SentenceTransformer) -> list:
    """Combine la recherche vectorielle et la recherche BM25 dans Qdrant."""

    # Recherche vectorielle : représentation du sens de la question.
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

    client = QdrantClient(url=QDRANT_URL, timeout=30)

    # Recherche hybride :
    # - le premier préchargement fait la recherche vectorielle ;
    # - le second cherche les mots exacts avec BM25 sur le champ payload "text" ;
    # - RRF fusionne les deux classements.
    resultat = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=vecteur,
                limit=CANDIDATS_PAR_RECHERCHE,
            ),
            models.Prefetch(
                query=models.TextQuery(text=question),
                using="text",
                limit=CANDIDATS_PAR_RECHERCHE,
            ),
        ],
        query=models.FusionQuery(
            fusion=models.Fusion.RRF,
        ),
        limit=TOP_K,
        with_payload=True,
    )

    return resultat.points


def preparer_contexte(points: list) -> tuple[str, list[dict]]:
    """Prépare les extraits pour Ollama et les références affichées à l’utilisateur."""

    blocs = []
    sources = []

    for point in points:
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

        # Le numéro de source est attribué après vérification du texte.
        source_id = f"S{len(sources) + 1}"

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
                # Le score est ici le score de fusion RRF,
                # pas un pourcentage de confiance.
                "score": point.score,
                "extrait": texte,
            }
        )

    return "\n\n".join(blocs), sources


def demander_a_ollama(question: str, contexte: str) -> str:
    """Envoie la question et les passages récupérés à Ollama."""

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

    print("Recherche hybride dans Qdrant : vecteurs + BM25…")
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
            f"page(s) {source['pages']} (score RRF {source['score']:.4f})"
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