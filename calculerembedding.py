"""Calcule les embeddings E5 des segments JSONL stockés dans MinIO."""

import io
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from minio import Minio
from sentence_transformers import SentenceTransformer


# Charge le fichier .env situé dans le même dossier que ce script.
load_dotenv(Path(__file__).with_name(".env"))

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
BUCKET = os.getenv("MINIO_BUCKET", "documents-rag")

MODEL_NAME = "intfloat/multilingual-e5-base"
BATCH_SIZE = 32


def creer_client_minio():
    """Crée le client MinIO avec les valeurs présentes dans .env."""
    if not MINIO_ACCESS_KEY or not MINIO_SECRET_KEY:
        raise SystemExit(
            "Identifiants MinIO absents. Vérifiez MINIO_ACCESS_KEY "
            "et MINIO_SECRET_KEY dans votre fichier .env."
        )

    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )


def main():
    client = creer_client_minio()

    if not client.bucket_exists(BUCKET):
        raise SystemExit(f"Bucket introuvable : {BUCKET}")

    sources = [
        objet.object_name
        for objet in client.list_objects(BUCKET, recursive=True)
        if objet.object_name.endswith(".chunks.jsonl")
    ]

    if not sources:
        raise SystemExit(
            f"Aucun fichier .chunks.jsonl trouvé dans le bucket {BUCKET}."
        )

    print(f"Chargement du modèle {MODEL_NAME}…")
    modele = SentenceTransformer(MODEL_NAME)
    print(f"Dimension des vecteurs : {modele.get_sentence_embedding_dimension()}")

    for nom_source in sources:
        print(f"\nTraitement : {nom_source}")

        reponse = client.get_object(BUCKET, nom_source)
        try:
            contenu = reponse.read().decode("utf-8")
        finally:
            reponse.close()
            reponse.release_conn()

        segments = [
            json.loads(ligne)
            for ligne in contenu.splitlines()
            if ligne.strip()
        ]

        if not segments:
            print("  Fichier vide, ignoré.")
            continue

        textes = []
        for segment in segments:
            texte = segment.get("text", "")
            if not isinstance(texte, str) or not texte.strip():
                raise ValueError(
                    f"Texte manquant ou invalide dans {nom_source} : {segment}"
                )

            # E5 attend le préfixe « passage: » pour les documents.
            textes.append("passage: " + texte.strip())

        vecteurs = modele.encode(
            textes,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        sortie = io.StringIO()

        for segment, vecteur in zip(segments, vecteurs):
            resultat = dict(segment)
            resultat["embedding_model"] = MODEL_NAME
            resultat["embedding"] = vecteur.tolist()

            sortie.write(json.dumps(resultat, ensure_ascii=False) + "\n")

        nom_destination = (
            nom_source.removesuffix(".chunks.jsonl") + ".embeddings.jsonl"
        )
        donnees = sortie.getvalue().encode("utf-8")

        client.put_object(
            BUCKET,
            nom_destination,
            io.BytesIO(donnees),
            length=len(donnees),
            content_type="application/x-ndjson; charset=utf-8",
        )

        print(f"  Segments vectorisés : {len(segments)}")
        print(f"  Résultat envoyé dans MinIO : {BUCKET}/{nom_destination}")

    print("\nCalcul des embeddings terminé.")
    print("Pour les questions, réutilisez ce modèle avec le préfixe « query: ».")


if __name__ == "__main__":
    main()