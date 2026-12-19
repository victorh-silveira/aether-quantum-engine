BEGIN;

ALTER TABLE contract_executions
  ADD COLUMN IF NOT EXISTS laya_signal_period_seconds INTEGER,
  ADD COLUMN IF NOT EXISTS laya_contract_duration_seconds INTEGER;

CREATE OR REPLACE VIEW contract_label_audit AS
SELECT c.contract_id, c.symbol, c.account_mode, c.direction,
       c.request_epoch_ms, c.ack_epoch_ms, c.date_start, c.date_expiry,
       c.entry_tick, c.entry_tick_time, c.exit_tick, c.exit_tick_time,
       c.buy_price, c.payout, c.profit, c.status,
       b0.epoch AS m5_entry_epoch, b0.close AS m5_entry_close,
       b1.epoch AS m5_exit_epoch, b1.close AS m5_exit_close,
       CASE c.direction WHEN 'CALL' THEN b1.close > b0.close
                        WHEN 'PUT' THEN b1.close < b0.close END AS m5_win,
       observed.spot_win,
       CASE WHEN official.settled THEN c.profit > 0 END AS broker_win,
       c.signal_prob, c.calibrated_call_prob, c.model_version,
       CASE WHEN label.win IS NOT NULL AND observed.score BETWEEN 0 AND 1 THEN
         power(observed.score - label.win::int, 2)
       END AS broker_brier,
       CASE WHEN label.win IS NOT NULL AND b0.close IS NOT NULL AND b1.close IS NOT NULL THEN
         (CASE c.direction WHEN 'CALL' THEN b1.close > b0.close
                           WHEN 'PUT' THEN b1.close < b0.close END) != label.win
       END AS is_label_mismatched,
       c.exit_tick - c.entry_tick AS broker_spot_delta,
       b1.close - b0.close AS m5_spot_delta,
       CASE WHEN c.laya_signal_period_seconds IS NULL OR c.laya_signal_period_seconds=300
            THEN c.entry_tick_time % 300 END AS entry_phase_seconds,
       c.exit_tick_time - c.entry_tick_time AS observed_duration_seconds,
       c.laya_signal_epoch, c.laya_signal_signature, c.laya_score_call, c.laya_score_put,
       c.laya_p_win_selected, c.laya_p_win_lower, c.laya_calibration_id,
       c.laya_execution_mode, c.laya_study_id, c.settlement_source,
       c.proposal_id, c.quote_price, c.quote_payout, c.quote_ev,
       CASE WHEN label.win IS NOT NULL AND c.laya_p_win_selected BETWEEN 0 AND 1
            AND c.laya_calibration_id IS NOT NULL THEN
         power(c.laya_p_win_selected - label.win::int, 2)
       END AS broker_brier_calibrated,
       label.win IS NOT NULL AS broker_label_available,
       label.win AS strict_win,
       CASE WHEN official.settled THEN c.entry_tick = c.exit_tick END AS spot_tie,
       official.refunded,
       CASE WHEN c.laya_signal_period_seconds = 60 AND c.laya_contract_duration_seconds = 60
                 AND c.date_expiry - c.date_start = 60 THEN 'm1'
            WHEN c.laya_signal_period_seconds = 60 OR c.laya_contract_duration_seconds = 60
                 THEN 'duracao_incompativel_ou_ausente'
            WHEN c.date_expiry - c.date_start = 300 THEN 'm5'
            WHEN c.date_expiry - c.date_start BETWEEN 1 AND 299 THEN 'legado_encurtado'
            ELSE 'duracao_incompativel_ou_ausente'
       END AS duration_cohort,
       c.laya_signal_period_seconds, c.laya_contract_duration_seconds,
       COALESCE(m1_entry.epoch, b0.epoch) AS signal_entry_epoch,
       COALESCE(m1_entry.close, b0.close) AS signal_entry_close,
       COALESCE(m1_exit.epoch, b1.epoch) AS signal_exit_epoch,
       COALESCE(m1_exit.close, b1.close) AS signal_exit_close,
       CASE c.direction
         WHEN 'CALL' THEN COALESCE(m1_exit.close, b1.close) > COALESCE(m1_entry.close, b0.close)
         WHEN 'PUT' THEN COALESCE(m1_exit.close, b1.close) < COALESCE(m1_entry.close, b0.close)
       END AS signal_win,
       CASE
         WHEN c.laya_signal_period_seconds = 60 THEN c.entry_tick_time % 60
         WHEN c.laya_signal_period_seconds IS NULL OR c.laya_signal_period_seconds = 300
           THEN c.entry_tick_time % 300
       END AS signal_entry_phase_seconds
FROM contract_executions c
CROSS JOIN LATERAL (
  SELECT c.settlement_source IN ('broker', 'profit_table') AND c.profit IS NOT NULL AS settled,
         c.settlement_source IN ('broker', 'profit_table') AND
           (c.profit = 0 OR lower(COALESCE(c.status, '')) IN ('refund', 'refunded', 'cancelled', 'canceled', 'void')) AS refunded
) official
CROSS JOIN LATERAL (
  SELECT CASE c.direction WHEN 'CALL' THEN c.exit_tick > c.entry_tick
                          WHEN 'PUT' THEN c.exit_tick < c.entry_tick END AS spot_win,
         CASE c.direction WHEN 'CALL' THEN c.laya_score_call
                          WHEN 'PUT' THEN c.laya_score_put END AS score
) observed
CROSS JOIN LATERAL (
  SELECT CASE WHEN official.settled AND NOT official.refunded
               AND observed.spot_win = (c.profit > 0)
               AND abs(c.entry_tick) < 'Infinity'::double precision
               AND abs(c.exit_tick) < 'Infinity'::double precision THEN
                observed.spot_win
              END AS win
) label
LEFT JOIN LATERAL (
  SELECT epoch, close FROM ohlc_bars
  WHERE (c.laya_signal_period_seconds IS NULL OR c.laya_signal_period_seconds=300)
    AND symbol=c.symbol AND granularity=300 AND epoch % 300=0
    AND ((c.laya_signal_epoch IS NOT NULL AND epoch=c.laya_signal_epoch) OR
         (c.laya_signal_epoch IS NULL AND epoch + 300 <= COALESCE(c.request_epoch_ms / 1000, c.date_start)))
  ORDER BY epoch DESC LIMIT 1
) b0 ON true
LEFT JOIN ohlc_bars b1 ON b1.symbol=c.symbol AND b1.granularity=300
  AND b1.epoch=b0.epoch + 300 AND b1.epoch % 300=0
LEFT JOIN LATERAL (
  SELECT epoch, close FROM ohlc_bars
  WHERE c.laya_signal_period_seconds=60
    AND symbol=c.symbol AND granularity=60 AND epoch=c.laya_signal_epoch AND epoch % 60=0
  ORDER BY time DESC LIMIT 1
) m1_entry ON true
LEFT JOIN LATERAL (
  SELECT epoch, close FROM ohlc_bars
  WHERE symbol=c.symbol AND granularity=60 AND epoch=m1_entry.epoch + 60
  ORDER BY time DESC LIMIT 1
) m1_exit ON true
WHERE c.contract_type IN ('CALL', 'PUT')
  AND (c.laya_signal_epoch IS NOT NULL OR (official.settled AND c.buy_price > 0));

COMMIT;
