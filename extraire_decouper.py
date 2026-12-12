import io
import json
import re
import sys
from pathlib import PurePosixPath

import pymupdf as fitz
from minio import Minio

import os
from dotenv import load_dotenv


load_dotenv()

client = Minio(
    os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000"),
    access_key=os.getenv("MINIO_ACCESS_KEY"),
    secret_key=os.getenv("MINIO_SECRET_KEY"),
    secure=False,
)

BUCKET = "documents-rag"

METADATA_MAP = {
    "code du travail-1714463246806.pdf":
        "code-du-travail.metadata.txt",

    "Dahir 1-17-109  portant promulgation de la loi 99-15-1790764537248.pdf":
        "Titre-Loi-n-99-15-instituant.txt",

    "Dahir n° 1-16 -121-1786610103373.pdf":
        "Dahir-fixant-les-cond.metadata.txt",

    "Dahir n° 1-18-94 portant promulgation de la loi n° 60-17 relative à l'organisation de la formation continue au profit des salariés du secteur pr-1762787289124.pdf":
        "loi-n-60-17metadata.txt",
}

# Détecte les titres Article 1, Article 1er, Article premier, Article 1 bis, etc.
ARTICLE_RE = re.compile(
    r"^\s*article\s+"
    r"(?P<num>premier|[0-9]+(?:er|e)?(?:[-/.][0-9]+)*(?:\s+(?:bis|ter|quater))?)"
    r"(?=\s|[:.)]|$)",
    re.IGNORECASE,
)


def nettoyer_texte(texte: str) -> str:
    texte = texte.replace("\x00", " ")
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


def lire_objet_minio(nom_objet: str) -> bytes:
    """Lit un objet MinIO en mémoire."""
    reponse = client.get_object(BUCKET, nom_objet)
    try:
        return reponse.read()
    finally:
        reponse.close()
        reponse.release_conn()


def extraire_articles(document_pdf):
    """
    Regroupe le texte du PDF par article.
    Chaque unité contient son texte et les pages où il apparaît.
    """
    unites = []
    titre_courant = "Préambule"
    lignes_courantes = []
    pages_courantes = set()
    nombre_articles = 0

    def terminer_unite():
        nonlocal lignes_courantes, pages_courantes

        texte = nettoyer_texte("\n".join(lignes_courantes))
        if texte:
            unites.append({
                "article": titre_courant,
                "text": texte,
                "pages": sorted(pages_courantes),
            })

        lignes_courantes = []
        pages_courantes = set()

    for numero_page, page in enumerate(document_pdf, start=1):
        texte_page = page.get_text("text")

        if not texte_page.strip():
            print(f"Attention : aucun texte extrait à la page {numero_page}.")
            continue

        for ligne in texte_page.splitlines():
            ligne_propre = ligne.strip()
            correspondance = ARTICLE_RE.match(ligne_propre)

            if correspondance:
                # Termine le préambule ou l'article précédent.
                terminer_unite()

                numero_article = correspondance.group("num").strip()
                titre_courant = f"Article {numero_article}"
                nombre_articles += 1

                lignes_courantes.append(ligne_propre)
                pages_courantes.add(numero_page)
            else:
                lignes_courantes.append(ligne_propre)
                pages_courantes.add(numero_page)

    terminer_unite()
    return unites, nombre_articles


def traiter_pdf(nom_pdf: str) -> None:
    print(f"\nTraitement : {nom_pdf}")

    pdf_bytes = lire_objet_minio(nom_pdf)
    document_pdf = fitz.open(stream=pdf_bytes, filetype="pdf")

    # Lit le fichier de métadonnées associé, s'il est indiqué dans METADATA_MAP.
    metadonnees = {}
    nom_metadata = METADATA_MAP.get(nom_pdf)

    if nom_metadata:
        metadata_text = lire_objet_minio(nom_metadata).decode(
            "utf-8-sig",
            errors="replace",
        ).strip()
        metadonnees = {"metadata_text": metadata_text}
    else:
        print("Attention : aucun fichier metadata associé dans METADATA_MAP.")

    unites, nombre_articles = extraire_articles(document_pdf)

    if nombre_articles == 0:
        print(
            "Aucun titre d'article détecté. "
            "Vérifiez la manière dont les titres apparaissent dans le texte extrait."
        )
        return

    lignes_jsonl = []

    for numero_segment, unite in enumerate(unites, start=1):
        pages = unite["pages"]
        pages_texte = ", ".join(map(str, pages))

        # Identifiant lisible : nom du PDF, article, numéro de segment.
        article_slug = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "-",
            unite["article"].lower(),
        ).strip("-")

        segment_id = (
            f"{PurePosixPath(nom_pdf).stem}"
            f"-{article_slug}-s{numero_segment}"
        )

        ligne = {
            "segment_id": segment_id,
            "document": nom_pdf,
            "article": unite["article"],
            "page": pages[0] if pages else None,
            "pages": pages,
            "chunk": numero_segment,
            "text": unite["text"],
            "metadata": metadonnees,
        }

        lignes_jsonl.append(
            json.dumps(ligne, ensure_ascii=False) + "\n"
        )

    contenu_jsonl = "".join(lignes_jsonl).encode("utf-8")
    nom_jsonl = f"{PurePosixPath(nom_pdf).stem}.chunks.jsonl"

    # Envoie le JSONL dans le même bucket MinIO.
    client.put_object(
        BUCKET,
        nom_jsonl,
        io.BytesIO(contenu_jsonl),
        length=len(contenu_jsonl),
        content_type="application/x-ndjson",
    )

    print(f"Pages du PDF : {len(document_pdf)}")
    print(f"Articles détectés : {nombre_articles}")
    print(f"Segments créés, préambule compris : {len(unites)}")
    print(f"JSONL envoyé dans MinIO : {BUCKET}/{nom_jsonl}")


def main() -> None:
    if not client.bucket_exists(BUCKET):
        sys.exit(f"Le bucket MinIO '{BUCKET}' n'existe pas.")

    objets = list(client.list_objects(BUCKET, recursive=True))
    pdfs = [
        objet.object_name
        for objet in objets
        if objet.object_name.lower().endswith(".pdf")
    ]

    if not pdfs:
        sys.exit(f"Aucun PDF trouvé dans le bucket '{BUCKET}'.")

    print(f"{len(pdfs)} PDF trouvé(s) dans le bucket '{BUCKET}'.")

    for nom_pdf in pdfs:
        try:
            traiter_pdf(nom_pdf)
        except Exception as erreur:
            print(f"Erreur pour '{nom_pdf}' : {erreur}")

    print("\nTraitement terminé.")


if __name__ == "__main__":
    main()