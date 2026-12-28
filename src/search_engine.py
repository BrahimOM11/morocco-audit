"""Moteur de recherche documentaire local pour notes d'audit et rapports annuels.

Basé sur `TfidfVectorizer` + similarité cosinus (sans clé API externe).
Charge en priorité les PDF extraits de `data/raw_pdfs/` via `pdf_parser.py`.
Si aucun PDF n'est présent, s'appuie sur un corpus de notes de démonstration
en français couvrant les 10 grandes entreprises marocaines suivies.
L'interface est pensée pour être branchée ultérieurement sur `document_chunks`
avec `pgvector` sous PostgreSQL / Supabase.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.pdf_parser import RAW_PDF_DIR, parse_directory

FRENCH_STOPWORDS = [
    "alors", "au", "aucuns", "aussi", "autre", "avant", "avec", "avoir", "bon",
    "car", "ce", "cela", "ces", "ceux", "chaque", "ci", "comme", "comment",
    "dans", "des", "du", "dedans", "dehors", "depuis", "devrait", "doit",
    "donc", "dos", "elle", "elles", "en", "encore", "essai", "est", "et",
    "eu", "fait", "faites", "fois", "font", "hors", "ici", "il", "ils", "je",
    "juste", "la", "le", "les", "leur", "là", "ma", "maintenant", "mais",
    "mes", "mine", "moins", "mon", "mot", "même", "ni", "nommés", "notre",
    "nous", "nouveaux", "ou", "où", "par", "parce", "parole", "pas",
    "personnes", "peut", "peu", "pièce", "plupart", "pour", "pourquoi",
    "quand", "que", "quel", "quelle", "quelles", "quels", "qui", "sa", "sans",
    "ses", "seulement", "si", "sien", "son", "sont", "sous", "soyez", "sujet",
    "sur", "ta", "tandis", "tellement", "tels", "tes", "ton", "tous", "tout",
    "trop", "très", "tu", "valeur", "voie", "voient", "vont", "votre", "vous",
    "vu", "ça", "étaient", "état", "étions", "été", "être", "un", "une", "de",
    "d", "l", "qu", "à", "aux", "se", "ne", "plus", "afin", "vers",
]


@dataclass
class AuditDocument:
    """Représentation d'un extrait indexé prêt pour `document_chunks`."""

    company: str
    fiscal_year: int | None
    source_file: str
    content: str


DEMO_AUDIT_NOTES: list[AuditDocument] = [
    AuditDocument(
        company="Attijariwafa Bank",
        fiscal_year=2025,
        source_file="note_audit_atw_2025_demo.txt",
        content=(
            "Revue du risque de crédit et des provisions : le coût du risque reste maîtrisé "
            "grâce à la diversification géographique en Afrique. La conformité réglementaire "
            "Bâle III et les ratios de solvabilité respectent les seuils de Bank Al-Maghrib."
        ),
    ),
    AuditDocument(
        company="Banque Centrale Populaire",
        fiscal_year=2025,
        source_file="note_audit_bcp_2025_demo.txt",
        content=(
            "Point d'attention bilanciel : progression de l'endettement subordonné et tension "
            "relative sur la liquidité immédiate. Les commissaires aux comptes recommandent "
            "un suivi rapproché des créances en souffrance et du coussin de trésorerie."
        ),
    ),
    AuditDocument(
        company="Maroc Telecom",
        fiscal_year=2024,
        source_file="note_audit_iam_2024_demo.txt",
        content=(
            "Provisions pour litiges réglementaires et concurrence : plusieurs procédures "
            "en cours font l'objet de provisions inscrites au bilan. La génération de flux "
            "de trésorerie opérationnels demeure solide pour couvrir les investissements fibre et 5G."
        ),
    ),
    AuditDocument(
        company="TAQA Morocco",
        fiscal_year=2025,
        source_file="note_audit_tqm_2025_demo.txt",
        content=(
            "Exposition aux matières premières énergétiques : les contrats de vente d'électricité "
            "limitent la volatilité des marges. La dette financière à long terme suit un échéancier "
            "compatible avec les flux de trésorerie prévisionnels."
        ),
    ),
    AuditDocument(
        company="TotalEnergies Marketing Maroc",
        fiscal_year=2025,
        source_file="note_audit_tma_2025_demo.txt",
        content=(
            "Alerte marge et effet stock : la baisse marquée des cours internationaux des "
            "produits pétroliers a pesé sur la marge nette et entraîné une dépréciation temporaire "
            "des stocks. Le cash-flow opérationnel devient négatif sur la période analysée."
        ),
    ),
    AuditDocument(
        company="LafargeHolcim Maroc",
        fiscal_year=2024,
        source_file="note_audit_lhm_2024_demo.txt",
        content=(
            "Structure financière saine et faible endettement : les investissements de "
            "décarbonation et d'énergie verte sont financés par la trésorerie interne. "
            "Les marges opérationnelles bénéficient de la maîtrise des coûts énergétiques."
        ),
    ),
    AuditDocument(
        company="Ciments du Maroc",
        fiscal_year=2024,
        source_file="note_audit_cma_2024_demo.txt",
        content=(
            "Solvabilité et trésorerie : le ratio de liquidité immédiate reste confortable "
            "avec un niveau d'endettement modéré par rapport aux fonds propres. Aucune réserve "
            "significative relevée sur le cycle achats-fournisseurs."
        ),
    ),
    AuditDocument(
        company="Label'Vie",
        fiscal_year=2024,
        source_file="note_audit_lbv_2024_demo.txt",
        content=(
            "Risque liquidité et croissance rapide : l'expansion soutenue du réseau de magasins "
            "explique la hausse du chiffre d'affaires mais accroît le besoin en fonds de roulement "
            "et la dette financière. Le cash-flow opérationnel négatif constitue un drapeau rouge "
            "prioritaire lors de la revue d'audit."
        ),
    ),
    AuditDocument(
        company="Cosumar",
        fiscal_year=2025,
        source_file="note_audit_csr_2025_demo.txt",
        content=(
            "Qualité du résultat et stocks agricoles : les subventions et mécanismes de "
            "compensation font l'objet d'un rapprochement systématique avec les créances clients. "
            "Les flux de trésorerie opérationnels couvrent correctement le résultat net."
        ),
    ),
    AuditDocument(
        company="Lesieur Cristal",
        fiscal_year=2024,
        source_file="note_audit_les_2024_demo.txt",
        content=(
            "Observation qualité du résultat : malgré une hausse notable du chiffre d'affaires, "
            "le ratio OCF sur résultat net se dégrade fortement sous l'effet de l'augmentation "
            "des créances clients et des stocks d'huiles brutes. Vérification approfondie des "
            "délais de recouvrement et des provisions recommandée."
        ),
    ),
]


class AuditSearchEngine:
    """Index local TF-IDF pour interroger les extraits d'audit en français."""

    def __init__(self, pdf_dir: Path = RAW_PDF_DIR) -> None:
        self.pdf_dir = pdf_dir
        self.documents: list[AuditDocument] = []
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=FRENCH_STOPWORDS,
            ngram_range=(1, 2),
            max_features=5000,
        )
        self._matrix = None
        self.source_mode = "demo_notes"

    def build_index(self) -> int:
        """Construit l'index à partir des PDF locaux ou du corpus de démonstration."""
        parsed_pdfs = parse_directory(self.pdf_dir)
        docs: list[AuditDocument] = []

        if parsed_pdfs:
            self.source_mode = "local_pdfs"
            for item in parsed_pdfs:
                source_file = str(item["source_file"])
                for chunk in item["chunks"]:
                    docs.append(
                        AuditDocument(
                            company=source_file.replace(".pdf", ""),
                            fiscal_year=None,
                            source_file=source_file,
                            content=chunk,
                        )
                    )

        if not docs:
            self.source_mode = "demo_notes"
            docs = list(DEMO_AUDIT_NOTES)

        self.documents = docs
        corpus = [f"{doc.company} {doc.content}" for doc in self.documents]
        self._matrix = self.vectorizer.fit_transform(corpus)
        return len(self.documents)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retourne les `top_k` extraits les plus pertinents pour la question posée."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        if self._matrix is None or not self.documents:
            self.build_index()

        query_vec = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vec, self._matrix).flatten()
        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            doc = self.documents[int(idx)]
            results.append(
                {
                    "company": doc.company,
                    "fiscal_year": doc.fiscal_year,
                    "source_file": doc.source_file,
                    "relevance_score": round(score, 4),
                    "excerpt": doc.content,
                }
            )
        return results


def main() -> None:
    engine = AuditSearchEngine()
    count = engine.build_index()
    print(f"Index construit ({count} extraits, source={engine.source_mode}).")
    sample_query = "cash-flow négatif et risque d'endettement"
    print(f"Requête test : '{sample_query}'")
    for hit in engine.search(sample_query, top_k=3):
        print(f"  - [{hit['relevance_score']:.3f}] {hit['company']} ({hit['source_file']})")
        print(f"    {hit['excerpt'][:140]}...")


if __name__ == "__main__":
    main()
