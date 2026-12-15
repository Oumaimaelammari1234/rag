"""Worker d'ingestion : récupère les tâches Redis et traite les PDF MinIO."""

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from minio import Minio
from redis import Redis


# Charge le .env situé à côté de ce script.
load_dotenv(Path(__file__).with_name(".env"))

BUCKET_PAR_DEFAUT = os.getenv("MINIO_BUCKET", "documents-rag")
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
QUEUE_NAME = os.getenv("INGESTION_QUEUE", "ingestion:queue")

# Le pipeline actuel et les scripts fournis traitent les PDF.
EXTENSIONS_AUTORISEES = {".pdf"}

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")

if not MINIO_ACCESS_KEY or not MINIO_SECRET_KEY:
    raise RuntimeError(
        "MINIO_ACCESS_KEY et MINIO_SECRET_KEY doivent être définies dans .env."
    )

client_minio = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

client_redis = Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=15,
)


def cle_etat(bucket: str, nom_objet: str) -> str:
    """Construit la clé Redis où l'état du document est enregistré."""
    return f"ingestion:status:{bucket}:{nom_objet}"


def enregistrer_etat(
    bucket: str,
    nom_objet: str,
    statut: str,
    message: str = "",
) -> None:
    """Enregistre le statut, le message et l'heure de mise à jour."""
    client_redis.hset(
        cle_etat(bucket, nom_objet),
        mapping={
            "bucket": bucket,
            "nom_objet": nom_objet,
            "statut": statut,
            "message": message,
            "mis_a_jour": datetime.now(timezone.utc).isoformat(),
        },
    )


def traiter_document(bucket: str, nom_objet: str) -> None:
    """Télécharge et traite uniquement le PDF indiqué dans la tâche Redis."""
    extension = Path(nom_objet).suffix.lower()

    if extension not in EXTENSIONS_AUTORISEES:
        print(f"Fichier ignoré, extension non prise en charge : {nom_objet}")
        return

    enregistrer_etat(bucket, nom_objet, "en_cours")
    print(f"Traitement en cours : {bucket}/{nom_objet}")

    try:
        with TemporaryDirectory(prefix="rag_ingestion_") as dossier_temporaire:
            chemin_local = Path(dossier_temporaire) / Path(nom_objet).name

            # Télécharge seulement l'objet indiqué par l'événement MinIO.
            client_minio.fget_object(
                bucket_name=bucket,
                object_name=nom_objet,
                file_path=str(chemin_local),
            )

            # Réutilise pipeline_ingestion.py :
            # extraction par article, métadonnées, embeddings et Qdrant.
            from pipeline_ingestion import traiter_fichier

            nombre_segments = traiter_fichier(
                chemin_fichier=chemin_local,
                nom_objet=nom_objet,
            )

        enregistrer_etat(
            bucket,
            nom_objet,
            "termine",
            message=f"{nombre_segments} segment(s) indexé(s).",
        )

        print(f"Traitement terminé : {nom_objet}")
        print(f"Segments indexés : {nombre_segments}")

    except Exception as erreur:
        detail = f"{type(erreur).__name__}: {erreur}"

        enregistrer_etat(
            bucket,
            nom_objet,
            "erreur",
            message=detail,
        )

        print(f"Erreur pendant le traitement de {nom_objet} : {detail}")
        traceback.print_exc()


def demarrer_worker() -> None:
    """Attend les nouvelles tâches dans Redis et les traite une par une."""
    try:
        client_redis.ping()
    except Exception as erreur:
        raise SystemExit(
            f"Impossible de joindre Redis ({REDIS_URL}) : {erreur}"
        ) from erreur

    try:
        if not client_minio.bucket_exists(BUCKET_PAR_DEFAUT):
            raise SystemExit(
                f"Bucket MinIO introuvable : {BUCKET_PAR_DEFAUT}"
            )
    except SystemExit:
        raise
    except Exception as erreur:
        raise SystemExit(
            f"Impossible de joindre MinIO ({MINIO_ENDPOINT}) : {erreur}"
        ) from erreur

    print(f"Worker démarré. Bucket : {BUCKET_PAR_DEFAUT}")
    print(f"File Redis : {QUEUE_NAME}")
    print("En attente d'un nouveau PDF…")

    while True:
        try:
            # BLPOP attend une tâche sans interroger Redis en continu.
            resultat = client_redis.blpop(QUEUE_NAME, timeout=10)

            if resultat is None:
                continue

            _, contenu = resultat
            tache = json.loads(contenu)

            bucket = tache.get("bucket", BUCKET_PAR_DEFAUT)
            nom_objet = tache["nom_objet"]

            traiter_document(bucket, nom_objet)

        except (json.JSONDecodeError, KeyError) as erreur:
            print(f"Tâche Redis invalide : {erreur}")

        except Exception as erreur:
            print(f"Erreur inattendue du worker : {erreur}")
            traceback.print_exc()
            time.sleep(2)


if __name__ == "__main__":
    demarrer_worker()
    