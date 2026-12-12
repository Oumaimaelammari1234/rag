import json
from minio import Minio

BUCKET = "documents-rag"

import os
from dotenv import load_dotenv

load_dotenv()

client = Minio(
    os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=False,
)
def lire_segments_depuis_minio():
    objets = client.list_objects(BUCKET, recursive=True)

    for objet in objets:
        if not objet.object_name.endswith(".chunks.jsonl"):
            continue

        reponse = client.get_object(BUCKET, objet.object_name)
        try:
            contenu = reponse.read().decode("utf-8")

            for numero_ligne, ligne in enumerate(contenu.splitlines(), start=1):
                if ligne.strip():
                    segment = json.loads(ligne)
                    yield objet.object_name, numero_ligne, segment
        finally:
            reponse.close()
            reponse.release_conn()

if __name__ == "__main__":
    for fichier, numero_ligne, segment in lire_segments_depuis_minio():
        print(
            fichier,
            numero_ligne,
            segment.get("article"),
            segment.get("page"),
        )