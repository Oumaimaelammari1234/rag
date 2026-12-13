"""API FastAPI pour l'assistant juridique RAG."""

import json
import os
from pathlib import Path
from urllib.parse import unquote_plus

from dotenv import load_dotenv
from fastapi import Header, Request
from redis import Redis

from contextlib import asynccontextmanager
from urllib.error import URLError

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from chat_rag_ollama import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    demander_a_ollama,
    preparer_contexte,
    rechercher_passages,
)


encodeur = None


load_dotenv(Path(__file__).with_name(".env"))

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "documents-rag")
MINIO_WEBHOOK_TOKEN = os.getenv("MINIO_WEBHOOK_TOKEN")
INGESTION_QUEUE = os.getenv("INGESTION_QUEUE", "ingestion:queue")

redis_client = Redis.from_url(REDIS_URL, decode_responses=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle d'embeddings au démarrage de l'API."""
    global encodeur
    encodeur = SentenceTransformer(EMBEDDING_MODEL)
    yield
    encodeur = None


app = FastAPI(
    title="Assistant juridique RAG",
    description="Questions sur les textes juridiques marocains avec Qdrant et Ollama.",
    version="1.0.0",
    lifespan=lifespan,
)

# Autorise une interface React locale lancée avec Vite.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="Question à poser sur le corpus juridique",
    )


@app.get("/")
def accueil():
    return {
        "message": "API de l'assistant juridique RAG",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "ollama_model": OLLAMA_MODEL,
    }





@app.post("/ask")
def ask(body: QuestionRequest):
    """Réutilise la recherche et la génération définies dans chat_rag_ollama.py."""
    if encodeur is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle d'embeddings n'est pas encore chargé.",
        )

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="La question est vide.")

    try:
        # Ces fonctions proviennent de chat_rag_ollama.py
        points = rechercher_passages(question, encodeur)
        contexte, sources = preparer_contexte(points)

        if not contexte:
            return {
                "question": question,
                "answer": (
                    "Je n'ai pas trouvé de passage exploitable pour répondre "
                    "à cette question."
                ),
                "sources": [],
            }

        reponse = demander_a_ollama(question, contexte)

    except URLError as erreur:
        raise HTTPException(
            status_code=503,
            detail=(
                "Impossible de joindre Ollama. Vérifie qu'Ollama est démarré "
                f"et que le modèle {OLLAMA_MODEL} est disponible."
            ),
        ) from erreur

    except Exception as erreur:
        raise HTTPException(
            status_code=503,
            detail=(
                "Erreur pendant la recherche ou la génération. Vérifie que "
                f"Qdrant est démarré et que la collection '{COLLECTION_NAME}' "
                f"existe. Détail : {erreur}"
            ),
        ) from erreur

    return {
        "question": question,
        "answer": reponse,
        "sources": sources,
    }
@app.get("/minio/events")
def verifier_webhook():
    return {"status": "ok"}
@app.post("/minio/events")
async def recevoir_evenement_minio(
    request: Request,
    authorization: str | None = Header(default=None),
):
    # Vérifie que l'appel vient du webhook MinIO configuré avec le même secret.
    if not MINIO_WEBHOOK_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="MINIO_WEBHOOK_TOKEN n'est pas configuré dans .env.",
        )

    if authorization != f"Bearer {MINIO_WEBHOOK_TOKEN}":
        raise HTTPException(status_code=401, detail="Jeton webhook invalide.")

    evenement = await request.json()
    ajouts = 0

    for record in evenement.get("Records", []):
        nom_evenement = record.get("eventName", "")
        s3 = record.get("s3", {})
        bucket = s3.get("bucket", {}).get("name", "")
        objet = s3.get("object", {})
        nom_objet = unquote_plus(objet.get("key", ""))

        # Ne traite que les nouveaux PDF du bucket prévu.
        if not nom_evenement.startswith("s3:ObjectCreated:"):
            continue
        if bucket != MINIO_BUCKET or not nom_objet.lower().endswith(".pdf"):
            continue

        cle_statut = f"ingestion:status:{bucket}:{nom_objet}"
        redis_client.hset(
            cle_statut,
            mapping={
                "bucket": bucket,
                "nom_objet": nom_objet,
                "statut": "en_attente",
                "message": "Notification reçue de MinIO.",
            },
        )

        redis_client.rpush(
            INGESTION_QUEUE,
            json.dumps(
                {"bucket": bucket, "nom_objet": nom_objet},
                ensure_ascii=False,
            ),
        )
        ajouts += 1

    return {"taches_ajoutees": ajouts}
