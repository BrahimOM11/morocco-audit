-- =============================================================================
-- Schéma relationnel PostgreSQL / Supabase avec extension pgvector
-- Projet : morocco-audit — Collecte, analyse d'anomalies et recherche documentaire
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Référentiel des entreprises cotées / suivies
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS companies (
    id          SERIAL          PRIMARY KEY,
    name        VARCHAR(150)    NOT NULL UNIQUE,
    ticker_cse  VARCHAR(16)     UNIQUE,
    sector      VARCHAR(80)     NOT NULL,
    country     VARCHAR(60)     NOT NULL DEFAULT 'Maroc'
);

-- -----------------------------------------------------------------------------
-- 2. États financiers annuels (en millions ou unités MAD selon la source)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS financial_statements (
    id                      SERIAL          PRIMARY KEY,
    company_id              INTEGER         NOT NULL REFERENCES companies (id) ON DELETE CASCADE,
    fiscal_year             INTEGER         NOT NULL CHECK (fiscal_year BETWEEN 2000 AND 2100),
    revenue_mad             NUMERIC(18, 2)  NOT NULL,
    net_income_mad          NUMERIC(18, 2)  NOT NULL,
    total_assets_mad        NUMERIC(18, 2)  NOT NULL CHECK (total_assets_mad > 0),
    total_debt_mad          NUMERIC(18, 2)  NOT NULL CHECK (total_debt_mad >= 0),
    cash_mad                NUMERIC(18, 2)  NOT NULL CHECK (cash_mad >= 0),
    operating_cash_flow_mad NUMERIC(18, 2)  NOT NULL,
    CONSTRAINT uq_financial_company_year UNIQUE (company_id, fiscal_year)
);

-- -----------------------------------------------------------------------------
-- 3. Alertes et scores de risque d'audit
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_alerts (
    id              SERIAL          PRIMARY KEY,
    company_id      INTEGER         NOT NULL REFERENCES companies (id) ON DELETE CASCADE,
    fiscal_year     INTEGER         NOT NULL CHECK (fiscal_year BETWEEN 2000 AND 2100),
    anomaly_score   NUMERIC(5, 2)   NOT NULL CHECK (anomaly_score BETWEEN 0 AND 100),
    risk_level      VARCHAR(20)     NOT NULL CHECK (risk_level IN ('Faible', 'Modéré', 'Élevé')),
    flags_json      JSONB           NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_alert_company_year UNIQUE (company_id, fiscal_year)
);

-- -----------------------------------------------------------------------------
-- 4. Extraits de rapports annuels / notes d'audit (vectorisation 384 dim.)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    id              SERIAL          PRIMARY KEY,
    company_id      INTEGER         REFERENCES companies (id) ON DELETE SET NULL,
    fiscal_year     INTEGER         CHECK (fiscal_year BETWEEN 2000 AND 2100),
    source_file     VARCHAR(255)    NOT NULL,
    content         TEXT            NOT NULL,
    embedding       vector(384)
);

-- Index utiles pour les filtres analytiques et la recherche vectorielle
CREATE INDEX IF NOT EXISTS idx_fin_statements_year ON financial_statements (fiscal_year);
CREATE INDEX IF NOT EXISTS idx_audit_alerts_risk ON audit_alerts (risk_level, anomaly_score DESC);
CREATE INDEX IF NOT EXISTS idx_doc_chunks_company_year ON document_chunks (company_id, fiscal_year);

-- Index vectoriel pgvector (à activer une fois les embeddings peuplés)
-- CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw
--     ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- -----------------------------------------------------------------------------
-- Requête de synthèse : derniers exercices classés par score de risque
-- -----------------------------------------------------------------------------
SELECT
    c.name                  AS entreprise,
    c.ticker_cse            AS ticker,
    c.sector                AS secteur,
    a.fiscal_year           AS exercice,
    a.anomaly_score         AS score_risque,
    a.risk_level            AS niveau_risque,
    a.flags_json            AS drapeaux_rouges
FROM audit_alerts AS a
INNER JOIN companies AS c
    ON c.id = a.company_id
ORDER BY a.anomaly_score DESC, a.fiscal_year DESC;
