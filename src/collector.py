"""Collecte modulaire de données financières pour grandes entreprises au Maroc.

Modes disponibles :
  - Mode démo / fallback (par défaut) : génère un jeu de données réaliste et
    reproductible pour 10 grandes entreprises marocaines sur 4 exercices
    (2022–2025), incluant quelques situations comptables atypiques afin de
    tester le détecteur d'anomalies. Les montants simulés ne constituent pas
    des états financiers audités officiels.
  - Mode live (`--live`) : interroge les pages publiques configurées
    (Bourse de Casablanca / AMMC) via `httpx` et `BeautifulSoup` pour extraire
    des métadonnées publiques (titres de publications, liens PDF), puis bascule
    proprement sur le jeu local si l'accès réseau ou la structure HTML diffère.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "morocco_financials.csv"

PUBLIC_SOURCES = {
    "ammc": "https://www.ammc.ma/fr/espace-emetteurs/etats-financiers",
    "casablanca_bourse": "https://www.casablanca-bourse.com/fr",
}

HEADERS = {
    "User-Agent": "morocco-audit-educational-collector/1.0 (+https://github.com/BrahimOM11/morocco-audit)"
}

# 10 grandes entreprises marocaines couvrant 6 secteurs (chiffres indicatifs simulés)
COMPANIES_PROFILE: list[dict[str, Any]] = [
    {
        "company_id": 1,
        "company_name": "Attijariwafa Bank",
        "ticker_cse": "ATW",
        "sector": "Banque",
        "base_revenue_mad": 29_400_000_000.0,
        "base_margin": 0.24,
        "debt_ratio": 0.72,
        "cash_ratio_of_debt": 0.22,
        "ocf_factor": 1.15,
    },
    {
        "company_id": 2,
        "company_name": "Banque Centrale Populaire",
        "ticker_cse": "BCP",
        "sector": "Banque",
        "base_revenue_mad": 22_100_000_000.0,
        "base_margin": 0.19,
        "debt_ratio": 0.74,
        "cash_ratio_of_debt": 0.18,
        "ocf_factor": 1.05,
    },
    {
        "company_id": 3,
        "company_name": "Maroc Telecom",
        "ticker_cse": "IAM",
        "sector": "Télécoms",
        "base_revenue_mad": 36_200_000_000.0,
        "base_margin": 0.17,
        "debt_ratio": 0.34,
        "cash_ratio_of_debt": 0.16,
        "ocf_factor": 1.35,
    },
    {
        "company_id": 4,
        "company_name": "TAQA Morocco",
        "ticker_cse": "TQM",
        "sector": "Énergie",
        "base_revenue_mad": 12_800_000_000.0,
        "base_margin": 0.11,
        "debt_ratio": 0.42,
        "cash_ratio_of_debt": 0.25,
        "ocf_factor": 1.40,
    },
    {
        "company_id": 5,
        "company_name": "TotalEnergies Marketing Maroc",
        "ticker_cse": "TMA",
        "sector": "Énergie",
        "base_revenue_mad": 15_600_000_000.0,
        "base_margin": 0.055,
        "debt_ratio": 0.38,
        "cash_ratio_of_debt": 0.29,
        "ocf_factor": 1.18,
    },
    {
        "company_id": 6,
        "company_name": "LafargeHolcim Maroc",
        "ticker_cse": "LHM",
        "sector": "Cimenterie",
        "base_revenue_mad": 8_200_000_000.0,
        "base_margin": 0.20,
        "debt_ratio": 0.29,
        "cash_ratio_of_debt": 0.31,
        "ocf_factor": 1.22,
    },
    {
        "company_id": 7,
        "company_name": "Ciments du Maroc",
        "ticker_cse": "CMA",
        "sector": "Cimenterie",
        "base_revenue_mad": 4_150_000_000.0,
        "base_margin": 0.21,
        "debt_ratio": 0.24,
        "cash_ratio_of_debt": 0.38,
        "ocf_factor": 1.19,
    },
    {
        "company_id": 8,
        "company_name": "Label'Vie",
        "ticker_cse": "LBV",
        "sector": "Distribution",
        "base_revenue_mad": 14_300_000_000.0,
        "base_margin": 0.038,
        "debt_ratio": 0.56,
        "cash_ratio_of_debt": 0.14,
        "ocf_factor": 1.10,
    },
    {
        "company_id": 9,
        "company_name": "Cosumar",
        "ticker_cse": "CSR",
        "sector": "Agroalimentaire",
        "base_revenue_mad": 10_100_000_000.0,
        "base_margin": 0.09,
        "debt_ratio": 0.31,
        "cash_ratio_of_debt": 0.33,
        "ocf_factor": 1.25,
    },
    {
        "company_id": 10,
        "company_name": "Lesieur Cristal",
        "ticker_cse": "LES",
        "sector": "Agroalimentaire",
        "base_revenue_mad": 5_750_000_000.0,
        "base_margin": 0.045,
        "debt_ratio": 0.35,
        "cash_ratio_of_debt": 0.21,
        "ocf_factor": 1.08,
    },
]

FISCAL_YEARS = [2022, 2023, 2024, 2025]
SEED = 42


def fetch_public_report_links(timeout: float = 10.0) -> list[dict[str, str]]:
    """Tente de collecter des liens publics de publications financières (AMMC / CSE).

    Respecte les limites standard HTTP sans contournement de sécurité. En cas
    d'indisponibilité ou de changement de DOM, retourne une liste vide.
    """
    discovered: list[dict[str, str]] = []
    with httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True) as client:
        for source_name, url in PUBLIC_SOURCES.items():
            try:
                response = client.get(url)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"[INFO] Source publique '{source_name}' indisponible ({exc}). Fallback actif.")
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            for link in soup.find_all("a", href=True):
                href = str(link["href"])
                if ".pdf" in href.lower():
                    discovered.append(
                        {
                            "source": source_name,
                            "title": link.get_text(strip=True) or "Publication financière",
                            "url": href,
                        }
                    )
                    if len(discovered) >= 20:
                        break
    return discovered


def build_demo_dataset(seed: int = SEED) -> pd.DataFrame:
    """Construit un jeu réaliste (10 entreprises x 4 exercices : 2022–2025)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for comp in COMPANIES_PROFILE:
        revenue = float(comp["base_revenue_mad"])
        # Multiplicateur d'actif cohérent avec le secteur (banques ont un bilan plus large)
        assets_multiplier = 9.5 if comp["sector"] == "Banque" else 1.45

        for year_idx, year in enumerate(FISCAL_YEARS):
            if year_idx > 0:
                growth = float(rng.uniform(0.01, 0.08))
                revenue *= 1.0 + growth

            net_margin = float(comp["base_margin"]) * float(rng.uniform(0.90, 1.12))
            net_income = revenue * net_margin
            total_assets = revenue * assets_multiplier * float(rng.uniform(0.96, 1.05))
            debt_ratio = float(comp["debt_ratio"]) * float(rng.uniform(0.93, 1.07))
            total_debt = total_assets * debt_ratio
            cash = total_debt * float(comp["cash_ratio_of_debt"]) * float(rng.uniform(0.85, 1.15))
            operating_cash_flow = net_income * float(comp["ocf_factor"]) * float(rng.uniform(0.88, 1.14))

            # Injection contrôlée d'anomalies réalistes sur 4 exercices pour valider l'audit
            if comp["ticker_cse"] == "LBV" and year == 2024:
                # Forte croissance du CA mais cash-flow opérationnel négatif + tension dette
                revenue *= 1.24
                operating_cash_flow = -abs(net_income) * 0.85
                total_debt = total_assets * 0.81
                cash *= 0.28
            elif comp["ticker_cse"] == "TMA" and year == 2025:
                # Chute de marge et résultat net négatif sous effet stock/prix énergie
                net_income = -revenue * 0.042
                operating_cash_flow = -revenue * 0.025
                cash *= 0.40
            elif comp["ticker_cse"] == "LES" and year == 2024:
                # Hausse du CA avec dégradation marquée de la qualité du résultat (OCF/RN faible)
                revenue *= 1.19
                operating_cash_flow = net_income * 0.18
                total_debt = total_assets * 0.77
            elif comp["ticker_cse"] == "BCP" and year == 2025:
                # Tension bilancielle / ratio d'endettement atypique vs historique
                total_debt = total_assets * 0.86
                cash *= 0.35

            rows.append(
                {
                    "company_id": int(comp["company_id"]),
                    "company_name": str(comp["company_name"]),
                    "ticker_cse": str(comp["ticker_cse"]),
                    "sector": str(comp["sector"]),
                    "country": "Maroc",
                    "fiscal_year": year,
                    "revenue_mad": round(revenue, 2),
                    "net_income_mad": round(net_income, 2),
                    "total_assets_mad": round(total_assets, 2),
                    "total_debt_mad": round(total_debt, 2),
                    "cash_mad": round(cash, 2),
                    "operating_cash_flow_mad": round(operating_cash_flow, 2),
                    "data_source": "demo_simulated",
                }
            )

    return pd.DataFrame(rows)


def collect_financials(live: bool = False) -> pd.DataFrame:
    """Point d'orchestration : collecte live optionnelle puis génération reproductible."""
    if live:
        links = fetch_public_report_links()
        print(f"[INFO] Liens PDF publics repérés : {len(links)}")
        for item in links[:5]:
            print(f"  - [{item['source']}] {item['title']} -> {item['url']}")

    df = build_demo_dataset()
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collecteur de états financiers marocains (mode démo ou sondage live)."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Tente de lister des publications PDF depuis les sources publiques AMMC/CSE.",
    )
    args = parser.parse_args()

    df = collect_financials(live=args.live)
    print("=== Collecte des données financières terminée ===")
    print(f"Fichier généré     : {OUTPUT_CSV_PATH}")
    print(f"Entreprises        : {df['company_name'].nunique()}")
    print(f"Secteurs couverts  : {df['sector'].nunique()} ({', '.join(sorted(df['sector'].unique()))})")
    print(f"Exercices          : {df['fiscal_year'].min()}–{df['fiscal_year'].max()}")
    print(f"Lignes enregistrées: {len(df)}")
    print("Note : données marquées 'demo_simulated' à des fins de démonstration reproductible.")


if __name__ == "__main__":
    main()
