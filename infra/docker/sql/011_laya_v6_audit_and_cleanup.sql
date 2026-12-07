-- Saneamento e auditoria SQL para Laya System 1 (v6.0.0 - R_10 M5).
-- Script idempotente: remove views/caggs legados de M15/indicadores e saneia contratos pending expirados.

DROP VIEW IF EXISTS contract_label_audit_m15;
DROP VIEW IF EXISTS contract_consensus_outcomes;
DROP VIEW IF EXISTS contract_model_outcomes;
DROP VIEW IF EXISTS indicator_broker_ev_status;

DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM timescaledb_information.continuous_aggregates
    WHERE view_name = 'candle_m15'
  ) THEN
    DROP MATERIALIZED VIEW candle_m15 CASCADE;
  END IF;
END
$$;

-- Marca contratos orfaos em 'pending' expirados ha mais de 15 minutos como 'expired_unsettled'.
UPDATE contract_executions
SET settlement_source = 'expired_unsettled',
    status = COALESCE(status, 'expired_unsettled'),
    updated_at = NOW()
WHERE settlement_source = 'pending'
  AND COALESCE(date_expiry, date_start + 300) IS NOT NULL
  AND COALESCE(date_expiry, date_start + 300) < EXTRACT(EPOCH FROM NOW())::bigint - 900;

CREATE INDEX IF NOT EXISTS contract_executions_settlement_source_idx
  ON contract_executions (settlement_source, date_start DESC);

DO $$
BEGIN
  IF to_regclass('public.contract_executions') IS NOT NULL THEN
    ALTER TABLE contract_executions ADD COLUMN IF NOT EXISTS trace_id TEXT;
    CREATE INDEX IF NOT EXISTS idx_contract_executions_trace_id
      ON contract_executions (trace_id) WHERE trace_id IS NOT NULL;
  END IF;
END
$$;
