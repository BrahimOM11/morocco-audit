"""Extraction de texte et détection de mots-clés d'audit depuis des rapports PDF.

Utilise PyMuPDF (`fitz`) pour lire les PDF déposés dans `data/raw_pdfs/`,
nettoyer le texte extrait, repérer les termes financiers/risques clés et
découper le contenu en extraits (`chunk_text`) prêts pour l'indexation
locale (TF-IDF) ou vectorielle (`document_chunks` / `pgvector`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"

RISK_KEYWORDS = [
    "endettement",
    "dette",
    "liquidité",
    "trésorerie",
    "provision",
    "litige",
    "risque de crédit",
    "flux de trésorerie",
    "fonds propres",
    "conformité",
    "réserve",
    "incertitude",
    "commissaire aux comptes",
    "marge",
    "solvabilité",
    "dépréciation",
]


def clean_text(raw_text: str) -> str:
    """Normalise les espaces et retours à la ligne d'un texte extrait de PDF."""
    text = raw_text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_keywords(text: str) -> dict[str, int]:
    """Compte les occurrences des principaux mots-clés financiers et d'audit."""
    lowered = text.lower()
    hits: dict[str, int] = {}
    for keyword in RISK_KEYWORDS:
        count = len(re.findall(r"\b" + re.escape(keyword) + r"\w*", lowered))
        if count > 0:
            hits[keyword] = count
    return dict(sorted(hits.items(), key=lambda item: item[1], reverse=True))


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Découpe un texte en segments propres avec chevauchement pour l'indexation."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if overlap >= chunk_size:
        raise ValueError("overlap doit être strictement inférieur à chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    words = cleaned.split()
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word) + 1
        if current_words and current_len + word_len > chunk_size:
            chunk = " ".join(current_words).strip()
            chunks.append(chunk)

            # Conserve un chevauchement approximatif de `overlap` caractères
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                overlap_words.insert(0, prev_word)
                overlap_len += len(prev_word) + 1
                if overlap_len >= overlap:
                    break
            current_words = overlap_words
            current_len = sum(len(w) + 1 for w in current_words)

        current_words.append(word)
        current_len += word_len

    if current_words:
        chunks.append(" ".join(current_words).strip())

    return chunks


def parse_pdf(pdf_path: Path, chunk_size: int = 600, overlap: int = 100) -> dict[str, Any]:
    """Extrait texte, mots-clés et extraits indexables d'un fichier PDF."""
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF (pymupdf) n'est pas installé. Exécutez `pip install -r requirements.txt`."
        )
    if not pdf_path.exists():
        raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

    pages_text: list[str] = []
    with fitz.open(pdf_path) as doc:
        page_count = len(doc)
        for page in doc:
            pages_text.append(page.get_text("text"))

    full_text = clean_text("\n".join(pages_text))
    keywords = extract_keywords(full_text)
    chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap)

    return {
        "source_file": pdf_path.name,
        "page_count": page_count,
        "char_count": len(full_text),
        "keywords": keywords,
        "chunks": chunks,
    }


def parse_directory(pdf_dir: Path = RAW_PDF_DIR) -> list[dict[str, Any]]:
    """Analyse l'ensemble des fichiers PDF présents dans `pdf_dir`."""
    if not pdf_dir.exists():
        return []
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    return [parse_pdf(pdf_file) for pdf_file in pdf_files]


def main() -> None:
    results = parse_directory()
    if not results:
        print(f"Aucun fichier PDF trouvé dans {RAW_PDF_DIR}.")
        print("Déposez des rapports annuels (.pdf) dans ce dossier pour lancer l'extraction.")
        return

    print(f"=== Extraction PDF terminée ({len(results)} document(s)) ===")
    for item in results:
        top_kw = ", ".join(f"{k} ({v})" for k, v in list(item["keywords"].items())[:5])
        print(
            f"- {item['source_file']} | {item['page_count']} pages | "
            f"{len(item['chunks'])} extraits | Mots-clés : {top_kw or 'aucun'}"
        )


if __name__ == "__main__":
    main()
