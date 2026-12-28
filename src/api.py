"""API REST FastAPI pour l'analyse d'anomalies comptables et la recherche d'audit.

Lancement en local :
    uvicorn src.api:app --reload
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.anomaly_detector import (
    MODEL_PATH,
    REPORT_CSV_PATH,
    score_single_statement,
)
from src.search_engine import AuditSearchEngine

_state: dict[str, Any] = {
    "model_bundle": None,
    "report_df": None,
    "search_engine": AuditSearchEngine(),
}


def load_artifacts() -> None:
    """Charge le rapport d'audit, le modèle IsolationForest et l'index documentaire."""
    if REPORT_CSV_PATH.exists():
        _state["report_df"] = pd.read_csv(REPORT_CSV_PATH)
    if MODEL_PATH.exists():
        _state["model_bundle"] = joblib.load(MODEL_PATH)
    engine: AuditSearchEngine = _state["search_engine"]
    engine.build_index()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Morocco Audit Analytics API",
    description=(
        "Service d'analyse des risques d'audit financier, de détection d'anomalies "
        "comptables (IsolationForest) et de recherche documentaire pour les grandes "
        "entreprises au Maroc."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class RatioAnalysisRequest(BaseModel):
    """Données financières soumises pour un diagnostic rapide d'anomalies."""

    company_name: str = Field(default="Entreprise évaluée", examples=["Distribution Atlas"])
    fiscal_year: int = Field(default=2025, ge=2000, le=2100, examples=[2025])
    revenue_mad: float = Field(..., gt=0, examples=[16_500_000_000.0])
    net_income_mad: float = Field(..., examples=[620_000_000.0])
    total_assets_mad: float = Field(..., gt=0, examples=[22_000_000_000.0])
    total_debt_mad: float = Field(..., ge=0, examples=[18_200_000_000.0])
    cash_mad: float = Field(..., ge=0, examples=[950_000_000.0])
    operating_cash_flow_mad: float = Field(..., examples=[-420_000_000.0])
    yoy_revenue_growth: float = Field(
        default=0.0,
        examples=[0.22],
        description="Croissance annuelle du CA exprimée en ratio (ex. 0.22 pour +22 %).",
    )


class AuditQuestionRequest(BaseModel):
    """Question en français adressée au moteur de recherche documentaire."""

    question: str = Field(
        ...,
        min_length=3,
        examples=["Quelles entreprises présentent un cash-flow négatif ou une tension de liquidité ?"],
    )
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health", tags=["Monitoring"])
def health_check() -> dict[str, Any]:
    """Retourne l'état du service et la disponibilité des artefacts."""
    engine: AuditSearchEngine = _state["search_engine"]
    return {
        "status": "ok",
        "report_loaded": _state["report_df"] is not None,
        "model_loaded": _state["model_bundle"] is not None,
        "indexed_chunks": len(engine.documents),
        "search_source": engine.source_mode,
    }


@app.get("/audit-risks", tags=["Audit"])
def get_audit_risks(
    sector: str | None = Query(default=None, description="Filtre par secteur (ex. Banque, Distribution)"),
    risk_level: Literal["Faible", "Modéré", "Élevé"] | None = Query(
        default=None,
        description="Filtre par niveau de risque",
    ),
    fiscal_year: int | None = Query(default=None, ge=2000, le=2100, description="Filtre par exercice"),
) -> dict[str, Any]:
    """Liste les entreprises analysées et leurs scores de risque d'audit."""
    df: pd.DataFrame | None = _state["report_df"]
    if df is None:
        raise HTTPException(
            status_code=503,
            detail="Rapport introuvable. Exécutez `python src/collector.py` puis `python src/anomaly_detector.py`.",
        )

    filtered = df.copy()
    if sector:
        filtered = filtered[filtered["sector"].str.lower() == sector.strip().lower()]
    if risk_level:
        filtered = filtered[filtered["risk_level"] == risk_level]
    if fiscal_year is not None:
        filtered = filtered[filtered["fiscal_year"] == fiscal_year]

    items: list[dict[str, Any]] = []
    for _, row in filtered.iterrows():
        items.append(
            {
                "company_name": str(row["company_name"]),
                "ticker_cse": str(row["ticker_cse"]),
                "sector": str(row["sector"]),
                "fiscal_year": int(row["fiscal_year"]),
                "anomaly_score": float(row["anomaly_score"]),
                "risk_level": str(row["risk_level"]),
                "net_margin": float(row["net_margin"]),
                "debt_to_assets": float(row["debt_to_assets"]),
                "cash_ratio": float(row["cash_ratio"]),
                "ocf_to_net_income": float(row["ocf_to_net_income"]),
                "yoy_revenue_growth": float(row["yoy_revenue_growth"]),
                "flags": json.loads(str(row["flags_json"])),
                "data_source": str(row.get("data_source", "demo_simulated")),
            }
        )

    return {
        "count": len(items),
        "filters": {
            "sector": sector,
            "risk_level": risk_level,
            "fiscal_year": fiscal_year,
        },
        "results": items,
    }


@app.post("/analyze-ratios", tags=["Audit"])
def analyze_ratios(payload: RatioAnalysisRequest) -> dict[str, Any]:
    """Calcule les ratios d'audit et retourne un score d'anomalie immédiat."""
    bundle: dict[str, Any] | None = _state["model_bundle"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle IsolationForest introuvable. Exécutez `python src/anomaly_detector.py`.",
        )

    diagnosis = score_single_statement(payload.model_dump(), bundle)
    return {
        "company_name": payload.company_name,
        "fiscal_year": payload.fiscal_year,
        **diagnosis,
    }


@app.post("/ask-audit", tags=["Recherche documentaire"])
def ask_audit(payload: AuditQuestionRequest) -> dict[str, Any]:
    """Recherche les passages les plus pertinents dans les notes et rapports indexés."""
    engine: AuditSearchEngine = _state["search_engine"]
    if not engine.documents:
        engine.build_index()

    hits = engine.search(payload.question, top_k=payload.top_k)
    return {
        "question": payload.question,
        "source_mode": engine.source_mode,
        "match_count": len(hits),
        "matches": hits,
    }
