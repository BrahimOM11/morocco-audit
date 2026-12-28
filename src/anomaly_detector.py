"""Détection non supervisée d'anomalies comptables pour l'audit financier.

Étapes :
  1. Charge `data/processed/morocco_financials.csv`.
  2. Calcule 5 ratios financiers clés :
     - `net_margin` (RN / CA)
     - `debt_to_assets` (Dette / Actif total)
     - `cash_ratio` (Trésorerie / Dette totale)
     - `ocf_to_net_income` (Cash-flow opérationnel / Résultat net)
     - `yoy_revenue_growth` (Croissance annuelle du CA)
  3. Entraîne un `IsolationForest` (avec `StandardScaler`) pour repérer les
     exercices atypiques.
  4. Calcule un score de risque normalisé (0–100), le niveau (`Faible`,
     `Modéré`, `Élevé`) et des explications lisibles (drapeaux rouges).
  5. Exporte `data/processed/audit_risk_report.csv` et sauvegarde le modèle
     calibré dans `models/audit_isolation_forest.joblib`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "morocco_financials.csv"
REPORT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "audit_risk_report.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "audit_isolation_forest.joblib"

RATIO_COLUMNS = [
    "net_margin",
    "debt_to_assets",
    "cash_ratio",
    "ocf_to_net_income",
    "yoy_revenue_growth",
]


def compute_financial_ratios(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Calcule les ratios financiers d'audit pour chaque entreprise et exercice."""
    df = df_raw.copy()
    df = df.sort_values(by=["company_name", "fiscal_year"]).reset_index(drop=True)

    df["net_margin"] = np.where(
        df["revenue_mad"] != 0,
        df["net_income_mad"] / df["revenue_mad"],
        0.0,
    )
    df["debt_to_assets"] = np.where(
        df["total_assets_mad"] > 0,
        df["total_debt_mad"] / df["total_assets_mad"],
        0.0,
    )
    df["cash_ratio"] = np.where(
        df["total_debt_mad"] > 0,
        df["cash_mad"] / df["total_debt_mad"],
        df["cash_mad"] / 1.0,
    )
    # Protection contre les résultats nets nuls ou très faibles / négatifs
    safe_net_income = np.where(
        np.abs(df["net_income_mad"]) >= 1.0,
        np.abs(df["net_income_mad"]),
        1.0,
    )
    ocf_ratio = np.where(
        df["net_income_mad"] > 0,
        df["operating_cash_flow_mad"] / safe_net_income,
        np.where(df["operating_cash_flow_mad"] < 0, -1.0, 0.5),
    )
    df["ocf_to_net_income"] = np.clip(ocf_ratio, -5.0, 5.0)

    if "yoy_revenue_growth" not in df.columns:
        df["yoy_revenue_growth"] = (
            df.groupby("company_name")["revenue_mad"]
            .pct_change()
            .fillna(0.0)
        )

    for col in RATIO_COLUMNS:
        df[col] = df[col].replace([np.inf, -np.inf], 0.0).fillna(0.0).round(4)

    return df


def build_rule_flags(row: pd.Series, is_statistical_outlier: bool) -> list[str]:
    """Génère des drapeaux rouges métier compréhensibles par un auditeur."""
    flags: list[str] = []

    yoy = float(row["yoy_revenue_growth"])
    ocf = float(row["operating_cash_flow_mad"])
    net_margin = float(row["net_margin"])
    debt_to_assets = float(row["debt_to_assets"])
    cash_ratio = float(row["cash_ratio"])
    ocf_to_ni = float(row["ocf_to_net_income"])

    if yoy >= 0.15 and ocf < 0:
        flags.append("Forte croissance du CA (+15 %+) avec cash-flow opérationnel négatif")
    elif ocf < 0:
        flags.append("Cash-flow opérationnel négatif sur l'exercice")

    if net_margin < 0:
        flags.append("Marge nette négative (perte d'exploitation ou nette)")

    if debt_to_assets >= 0.75:
        flags.append("Taux d'endettement élevé (dette / actif >= 75 %)")

    if cash_ratio < 0.10:
        flags.append("Liquidité immédiate tendue (trésorerie / dette < 10 %)")

    if float(row["net_income_mad"]) > 0 and ocf_to_ni < 0.50:
        flags.append("Qualité du résultat faible (OCF / résultat net < 0,50)")

    if is_statistical_outlier:
        flags.append("Profil de ratios atypique détecté par IsolationForest")

    return flags


def normalize_scores(raw_decision_scores: np.ndarray, low: float, high: float) -> np.ndarray:
    """Convertit les scores IsolationForest (plus bas = plus anormal) vers [0, 100]."""
    spread = high - low
    if spread <= 1e-9:
        return np.full_like(raw_decision_scores, 50.0, dtype=float)
    normalized = (high - raw_decision_scores) / spread * 100.0
    return np.round(np.clip(normalized, 0.0, 100.0), 2)


def classify_risk_level(score: float, flag_count: int) -> str:
    """Associe un niveau de risque clair en tenant compte du score et des alertes."""
    if score >= 65.0 or flag_count >= 3:
        return "Élevé"
    if score >= 35.0 or flag_count >= 1:
        return "Modéré"
    return "Faible"


def train_and_evaluate(input_csv: Path = INPUT_CSV_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Entraîne IsolationForest, génère le rapport et sauvegarde les artefacts."""
    if not input_csv.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_csv}. Exécutez d'abord `python src/collector.py`."
        )

    df_raw = pd.read_csv(input_csv)
    df = compute_financial_ratios(df_raw)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.12,
                    random_state=42,
                ),
            ),
        ]
    )

    X = df[RATIO_COLUMNS].to_numpy(dtype=float)
    pipeline.fit(X)

    decision_scores = pipeline.decision_function(X)
    predictions = pipeline.predict(X)  # -1 = anomalie, 1 = normal

    score_min = float(np.min(decision_scores))
    score_max = float(np.max(decision_scores))
    anomaly_scores = normalize_scores(decision_scores, low=score_min, high=score_max)

    df["anomaly_score"] = anomaly_scores
    df["is_anomaly"] = (predictions == -1).astype(int)

    flags_list: list[str] = []
    risk_levels: list[str] = []
    for idx, row in df.iterrows():
        flags = build_rule_flags(row, is_statistical_outlier=bool(row["is_anomaly"] == 1))
        # Bonus léger de cohérence si plusieurs règles comptables sont déclenchées
        adjusted_score = min(100.0, round(float(row["anomaly_score"]) + max(0, len(flags) - 1) * 5.0, 2))
        df.at[idx, "anomaly_score"] = adjusted_score
        flags_list.append(json.dumps(flags, ensure_ascii=False))
        risk_levels.append(classify_risk_level(adjusted_score, len(flags)))

    df["flags_json"] = flags_list
    df["risk_level"] = risk_levels

    df = df.sort_values(by=["anomaly_score", "fiscal_year"], ascending=[False, False]).reset_index(drop=True)

    REPORT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_CSV_PATH, index=False, encoding="utf-8")

    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "ratio_columns": RATIO_COLUMNS,
        "score_min": score_min,
        "score_max": score_max,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    return df, bundle


def score_single_statement(payload: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Évalue instantanément un exercice financier unique avec le modèle entraîné."""
    row_dict = {
        "company_name": payload.get("company_name", "Entreprise"),
        "fiscal_year": payload.get("fiscal_year", 2025),
        "revenue_mad": float(payload["revenue_mad"]),
        "net_income_mad": float(payload["net_income_mad"]),
        "total_assets_mad": float(payload["total_assets_mad"]),
        "total_debt_mad": float(payload["total_debt_mad"]),
        "cash_mad": float(payload["cash_mad"]),
        "operating_cash_flow_mad": float(payload["operating_cash_flow_mad"]),
        "yoy_revenue_growth": float(payload.get("yoy_revenue_growth", 0.0)),
    }
    df_one = compute_financial_ratios(pd.DataFrame([row_dict]))
    ratio_cols = list(bundle["ratio_columns"])
    X_one = df_one[ratio_cols].to_numpy(dtype=float)

    pipeline: Pipeline = bundle["pipeline"]
    raw_score = float(pipeline.decision_function(X_one)[0])
    is_outlier = bool(pipeline.predict(X_one)[0] == -1)

    base_score = float(
        normalize_scores(
            np.array([raw_score]),
            low=float(bundle["score_min"]),
            high=float(bundle["score_max"]),
        )[0]
    )
    row = df_one.iloc[0]
    flags = build_rule_flags(row, is_statistical_outlier=is_outlier)
    final_score = min(100.0, round(base_score + max(0, len(flags) - 1) * 5.0, 2))
    risk_level = classify_risk_level(final_score, len(flags))

    return {
        "anomaly_score": final_score,
        "risk_level": risk_level,
        "is_statistical_outlier": is_outlier,
        "ratios": {col: float(row[col]) for col in ratio_cols},
        "flags": flags,
    }


def main() -> None:
    df_report, _bundle = train_and_evaluate()
    counts = df_report["risk_level"].value_counts()

    print("============================================================")
    print("  MOROCCO AUDIT — RAPPORT DE DÉTECTION D'ANOMALIES")
    print("============================================================")
    print(f"Exercices analysés : {len(df_report)}")
    print(f"Risque Élevé       : {int(counts.get('Élevé', 0))}")
    print(f"Risque Modéré      : {int(counts.get('Modéré', 0))}")
    print(f"Risque Faible      : {int(counts.get('Faible', 0))}")
    print("------------------------------------------------------------")
    print("[TOP 5 EXERCICES À SURVEILLER]")
    top5 = df_report.head(5)
    for _, row in top5.iterrows():
        flags = json.loads(str(row["flags_json"]))
        first_flag = flags[0] if flags else "Aucune alerte règle"
        print(
            f"  - {row['company_name']} ({row['ticker_cse']}) {int(row['fiscal_year'])} | "
            f"Score: {row['anomaly_score']:.2f}/100 [{row['risk_level']}] | {first_flag}"
        )
    print("------------------------------------------------------------")
    print(f"Rapport CSV : {REPORT_CSV_PATH}")
    print(f"Modèle      : {MODEL_PATH}")
    print("============================================================")


if __name__ == "__main__":
    main()
