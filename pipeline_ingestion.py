"""Pipeline d'ingestion d'un document précis : PDF -> segments -> embeddings -> Qdrant."""

import io
import json
import os
import re
from pathlib import Path, PurePosixPath

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


# Charge .env avant d'importer les scripts du projet.
load_dotenv(Path(__file__).with_name(".env"))

import calculerembedding as calcul_embeddings
import extraire_decouper as extracteur
import indexer_embedding_qdrant as indexeur


BUCKET = os.getenv("MINIO_BUCKET", "documents-rag")
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    calcul_embeddings.MODEL_NAME,
)
BATCH_EMBEDDINGS = getattr(calcul_embeddings, "BATCH_SIZE", 32)

_modele = None


def obtenir_modele() -> SentenceTransformer:
    """Charge le modèle une seule fois, puis le réutilise."""
    global _modele

    if _modele is None:
        print(f"Chargement du modèle d'embeddings : {MODEL_NAME}")
        _modele = SentenceTransformer(MODEL_NAME)

    return _modele


def creer_segments(chemin_fichier: Path, nom_objet: str) -> list[dict]:
    """Reprend le découpage par article de extraire_decouper.py."""
    extension = chemin_fichier.suffix.lower()

    if extension != ".pdf":
        raise ValueError(
            f"Format non encore pris en charge par le pipeline actuel : {extension}. "
            "Les scripts fournis traitent les PDF."
        )

    pdf = extracteur.fitz.open(str(chemin_fichier))
    try:
        unites, nombre_articles = extracteur.extraire_articles(pdf)
        nombre_pages = len(pdf)
    finally:
        pdf.close()

    if nombre_articles == 0:
        raise ValueError(
            f"Aucun titre d'article détecté dans {nom_objet}. "
            "Le document n'a pas été découpé."
        )

    # Conserve le fichier metadata associé défini dans METADATA_MAP.
    metadonnees = {}
    nom_metadata = extracteur.METADATA_MAP.get(PurePosixPath(nom_objet).name)

    if nom_metadata:
        texte_metadata = extracteur.lire_objet_minio(nom_metadata).decode(
            "utf-8-sig",
            errors="replace",
        ).strip()
        metadonnees = {"metadata_text": texte_metadata}
    else:
        print(f"Aucun fichier metadata associé à {nom_objet} dans METADATA_MAP.")

    segments = []

    for numero_segment, unite in enumerate(unites, start=1):
        article_slug = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "-",
            unite["article"].lower(),
        ).strip("-")

        segment_id = (
            f"{PurePosixPath(nom_objet).stem}"
            f"-{article_slug}-s{numero_segment}"
        )

        pages = unite["pages"]

        segments.append({
            "segment_id": segment_id,
            "document": PurePosixPath(nom_objet).name,
            "article": unite["article"],
            "page": pages[0] if pages else None,
            "pages": pages,
            "chunk": numero_segment,
            "text": unite["text"],
            "metadata": metadonnees,
        })

    print(f"Pages lues : {nombre_pages}")
    print(f"Articles détectés : {nombre_articles}")
    print(f"Segments créés : {len(segments)}")

    return segments


def enregistrer_jsonl_minio(nom_objet: str, segments: list[dict]) -> str:
    """Enregistre les segments sans embeddings dans MinIO."""
    nom_chunks = f"{PurePosixPath(nom_objet).with_suffix('')}.chunks.jsonl"

    contenu = "".join(
        json.dumps(segment, ensure_ascii=False) + "\n"
        for segment in segments
    ).encode("utf-8")

    client_minio = calcul_embeddings.creer_client_minio()
    client_minio.put_object(
        BUCKET,
        nom_chunks,
        io.BytesIO(contenu),
        length=len(contenu),
        content_type="application/x-ndjson; charset=utf-8",
    )

    print(f"Segments sauvegardés dans MinIO : {BUCKET}/{nom_chunks}")
    return nom_chunks


def calculer_et_enregistrer_embeddings(
    nom_chunks: str,
    segments: list[dict],
) -> tuple[str, list[dict]]:
    """Calcule les vecteurs E5 et enregistre le JSONL enrichi dans MinIO."""
    modele = obtenir_modele()

    textes = []
    for segment in segments:
        texte = segment.get("text", "")
        if not isinstance(texte, str) or not texte.strip():
            raise ValueError(
                f"Segment sans texte valide : {segment.get('segment_id')}"
            )
        textes.append("passage: " + texte.strip())

    vecteurs = modele.encode(
        textes,
        batch_size=BATCH_EMBEDDINGS,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    segments_enrichis = []

    for segment, vecteur in zip(segments, vecteurs):
        enrichi = dict(segment)
        enrichi["embedding_model"] = MODEL_NAME
        enrichi["embedding"] = vecteur.tolist()
        segments_enrichis.append(enrichi)

    nom_embeddings = nom_chunks.removesuffix(".chunks.jsonl") + ".embeddings.jsonl"

    contenu = "".join(
        json.dumps(segment, ensure_ascii=False) + "\n"
        for segment in segments_enrichis
    ).encode("utf-8")

    client_minio = calcul_embeddings.creer_client_minio()
    client_minio.put_object(
        BUCKET,
        nom_embeddings,
        io.BytesIO(contenu),
        length=len(contenu),
        content_type="application/x-ndjson; charset=utf-8",
    )

    print(f"Embeddings sauvegardés dans MinIO : {BUCKET}/{nom_embeddings}")
    return nom_embeddings, segments_enrichis


def indexer_dans_qdrant(
    nom_embeddings: str,
    segments: list[dict],
) -> int:
    """Réutilise les identifiants et payloads de indexer_embedding_qdrant.py."""
    client_qdrant = QdrantClient(
        url=indexeur.QDRANT_URL,
        timeout=30,
    )

    if not client_qdrant.collection_exists(indexeur.COLLECTION_NAME):
        raise RuntimeError(
            f"Collection Qdrant introuvable : {indexeur.COLLECTION_NAME}"
        )

    collection = client_qdrant.get_collection(indexeur.COLLECTION_NAME)
    config_vecteurs = collection.config.params.vectors

    if isinstance(config_vecteurs, dict):
        dimension = next(iter(config_vecteurs.values())).size
    else:
        dimension = config_vecteurs.size

    if dimension != indexeur.VECTOR_SIZE:
        raise ValueError(
            f"Dimension Qdrant incorrecte : {dimension}; "
            f"attendu : {indexeur.VECTOR_SIZE}."
        )

    points = []

    for numero_ligne, segment in enumerate(segments, start=1):
        vecteur = segment.get("embedding")

        if not isinstance(vecteur, list) or len(vecteur) != indexeur.VECTOR_SIZE:
            raise ValueError(
                f"Vecteur absent ou incorrect pour "
                f"{segment.get('segment_id')}."
            )

        point = models.PointStruct(
            id=indexeur.qdrant_point_id(
                nom_embeddings,
                segment,
                numero_ligne,
            ),
            vector=vecteur,
            payload=indexeur.payload_from_row(
                segment,
                nom_embeddings,
                numero_ligne,
            ),
        )
        points.append(point)

    taille_lot = indexeur.BATCH_SIZE

    for debut in range(0, len(points), taille_lot):
        lot = points[debut:debut + taille_lot]
        client_qdrant.upsert(
            collection_name=indexeur.COLLECTION_NAME,
            points=lot,
            wait=True,
        )

    print(
        f"{len(points)} segment(s) indexé(s) dans "
        f"Qdrant / {indexeur.COLLECTION_NAME}"
    )
    return len(points)


def traiter_fichier(chemin_fichier: Path, nom_objet: str) -> int:
    """
    Traite le PDF local téléchargé par le worker.

    Retourne le nombre de segments indexés dans Qdrant.
    """
    chemin_fichier = Path(chemin_fichier)

    if not chemin_fichier.is_file():
        raise FileNotFoundError(f"Fichier local introuvable : {chemin_fichier}")

    if chemin_fichier.suffix.lower() != ".pdf":
        raise ValueError(
            "Cette première version de traiter_fichier() prend en charge "
            "les PDF. DOCX et TXT seront ajoutés ensuite."
        )

    segments = creer_segments(chemin_fichier, nom_objet)

    nom_chunks = enregistrer_jsonl_minio(nom_objet, segments)

    nom_embeddings, segments_enrichis = calculer_et_enregistrer_embeddings(
        nom_chunks,
        segments,
    )

    return indexer_dans_qdrant(nom_embeddings, segments_enrichis)