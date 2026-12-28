# morocco-audit

Pipeline de collecte de données financières, détection d'anomalies comptables et recherche documentaire conçu pour l'audit des grandes entreprises au Maroc.

## Contexte et objectif métier

Lors d'une mission d'audit financier ou de revue analytique, les équipes consacrent un temps important à rassembler les états financiers, calculer les ratios de cohérence et relire les notes annexes pour repérer des signaux faibles (croissance du chiffre d'affaires déconnectée de la trésorerie, hausse rapide de l'endettement, provisions pour litiges, dégradation de la qualité du résultat).

Ce projet propose une base technique modulaire pour :

1. **Structurer la collecte** des états financiers et publications publiques (Bourse de Casablanca / AMMC), avec un mode de démonstration reproductible en local.
2. **Extraire et découper les rapports PDF** (`pymupdf`) afin d'identifier les mots-clés de risque et préparer une base documentaire indexable.
3. **Repérer les exercices atypiques** grâce à des ratios d'audit standardisés et un modèle non supervisé (`IsolationForest`), accompagnés d'explications métier lisibles.
4. **Interroger les notes d'audit en français** via une recherche locale TF-IDF + similarité cosinus, prête à être raccordée à `pgvector`.
5. **Exposer les résultats** via une API REST FastAPI documentée (Swagger).

## Architecture

```text
+-----------------------------------+
|  Sources publiques (AMMC / CSE)   |
|  + rapports PDF (data/raw_pdfs/)  |
+--------+-----------------+--------+
         |                 |
         v                 v
+-----------------+  +--------------------+
| src/collector.py|  | src/pdf_parser.py  |
| httpx + BS4 /   |  | PyMuPDF (fitz) +   |
| fallback démo   |  | découpage / mots-  |
| (10 groupes x   |  | clés d'audit       |
|  4 exercices)   |  +---------+----------+
+--------+--------+            |
         |                     |
         v                     v
+-----------------------------------------+
|     PostgreSQL / Supabase (pgvector)    |
|  sql/schema.sql : companies,            |
|  financial_statements, audit_alerts,    |
|  document_chunks (vector(384))          |
+--------+---------------------+----------+
         |                     |
         v                     v
+----------------------+  +-----------------------+
|src/anomaly_detector  |  | src/search_engine.py  |
| Ratios d'audit +     |  | TF-IDF + cosinus      |
| IsolationForest +    |  | (extensible pgvector) |
| drapeaux rouges      |  +-----------+-----------+
+----------+-----------+              |
           |                          |
           +------------+-------------+
                        v
             +--------------------+
             |    src/api.py      |
             | FastAPI :          |
             | - GET /health      |
             | - GET /audit-risks |
             | - POST /analyze-   |
             |   ratios           |
             | - POST /ask-audit  |
             +--------------------+
```

## Structure du projet

```text
morocco-audit/
├── data/
│   ├── raw_pdfs/             # Rapports annuels PDF à analyser (optionnel)
│   └── processed/            # Données financières et rapport de risques (CSV)
├── sql/
│   └── schema.sql            # Schéma PostgreSQL / Supabase compatible pgvector
├── src/
│   ├── collector.py          # Collecte publique + mode démo reproductible
│   ├── pdf_parser.py         # Extraction texte, mots-clés et chunking PDF
│   ├── anomaly_detector.py   # Ratios, IsolationForest et alertes métier
│   ├── search_engine.py      # Recherche documentaire locale TF-IDF
│   └── api.py                # Service REST FastAPI
├── requirements.txt
├── .gitignore
└── README.md
```

## Conformité et sources de données

- En mode par défaut (démo/fallback), `src/collector.py` génère des chiffres **simulés et indicatifs** pour 10 grandes entreprises marocaines (secteurs : Banque, Télécoms, Énergie, Cimenterie, Distribution, Agroalimentaire) sur 4 exercices (`2022–2025`), marqués explicitement `data_source = demo_simulated`. Ces données ne représentent pas des états financiers officiels audités.
- Le mode `--live` interroge uniquement des pages publiques accessibles sans authentification ni contournement de sécurité (`httpx` avec `User-Agent` explicite et timeout).
- Le moteur de recherche documentaire utilise les PDF placés dans `data/raw_pdfs/` lorsqu'ils existent ; à défaut, il indexe un jeu de notes d'audit fictives en français afin de permettre le test immédiat de l'API.

## Installation et lancement en local

```bash
# 1. Cloner le dépôt
git clone https://github.com/BrahimOM11/morocco-audit.git
cd morocco-audit

# 2. Créer et activer un environnement virtuel
python -m venv venv
# Windows (PowerShell) :
venv\Scripts\Activate.ps1
# Linux / macOS :
# source venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Générer le jeu de données financières (mode démo)
python src/collector.py
# Optionnel : tenter un repérage de liens PDF publics
# python src/collector.py --live

# 5. Lancer la détection d'anomalies et générer le rapport
python src/anomaly_detector.py

# 6. (Optionnel) Analyser vos PDF placés dans data/raw_pdfs/
python src/pdf_parser.py

# 7. Démarrer l'API FastAPI
uvicorn src.api:app --reload
```

Documentation interactive accessible sur `http://127.0.0.1:8000/docs`.

## Exemples d'appels API

### État du service

```bash
curl http://127.0.0.1:8000/health
```

### Liste filtrée des risques d'audit

```bash
curl "http://127.0.0.1:8000/audit-risks?risk_level=%C3%89lev%C3%A9"
```

### Analyse à la demande de ratios financiers

```bash
curl -X POST "http://127.0.0.1:8000/analyze-ratios" \
  -H "Content-Type: application/json" \
  -d '{
    "company_name": "Distribution Atlas",
    "fiscal_year": 2025,
    "revenue_mad": 16500000000,
    "net_income_mad": 620000000,
    "total_assets_mad": 22000000000,
    "total_debt_mad": 18200000000,
    "cash_mad": 950000000,
    "operating_cash_flow_mad": -420000000,
    "yoy_revenue_growth": 0.22
  }'
```

### Recherche documentaire en français

```bash
curl -X POST "http://127.0.0.1:8000/ask-audit" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "cash-flow opérationnel négatif et risque d endettement",
    "top_k": 3
  }'
```

## Résultats observés

Synthèse obtenue après l'exécution de `python src/collector.py` puis `python src/anomaly_detector.py` (`40` exercices analysés : `10` entreprises sur `2022–2025`, données simulées de démonstration) :

- **Risque Élevé** : `4` exercices
- **Risque Modéré** : `3` exercices
- **Risque Faible** : `33` exercices

| Entreprise | Ticker | Exercice | Score (/100) | Niveau | Premier signal détecté |
| :--- | :---: | :---: | ---: | :---: | :--- |
| Label'Vie | LBV | 2024 | 100.00 | Élevé | Forte croissance du CA (+15 %+) avec cash-flow opérationnel négatif |
| TotalEnergies Marketing Maroc | TMA | 2025 | 99.22 | Élevé | Cash-flow opérationnel négatif sur l'exercice |
| Lesieur Cristal | LES | 2024 | 96.00 | Élevé | Taux d'endettement élevé (dette / actif >= 75 %) |
| Banque Centrale Populaire | BCP | 2025 | 55.57 | Élevé | Taux d'endettement élevé (dette / actif >= 75 %) |
| Ciments du Maroc | CMA | 2024 | 27.03 | Modéré | Profil de ratios atypique détecté par IsolationForest |

L'API FastAPI a été vérifiée sur les quatre points d'entrée (`/health`, `/audit-risks`, `/analyze-ratios` et `/ask-audit`).

## Auteur

**Brahim Omrani**  
Élève ingénieur en Management des Systèmes d'Information — ESITH Casablanca

- GitHub : [https://github.com/BrahimOM11/morocco-audit](https://github.com/BrahimOM11/morocco-audit)
- LinkedIn : [https://www.linkedin.com/in/omrani-brahim](https://www.linkedin.com/in/omrani-brahim)
