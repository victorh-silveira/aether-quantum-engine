"""Instrumentacao automatica de metricas de negocio seguindo o padrao OpenTelemetry."""

from __future__ import annotations

import importlib
import logging
import math
import time

from src.infrastructure.telemetry.prometheus_business_format import format_business_prometheus_metrics
from src.infrastructure.telemetry.prometheus_runtime_metrics import RuntimeTelemetryState


logger = logging.getLogger("AETH")

try:
    otel_metrics = importlib.import_module("opentelemetry.metrics")
    _OTEL_SDK_AVAILABLE = True
except ImportError:
    otel_metrics, _OTEL_SDK_AVAILABLE = None, False


class BusinessMetricsInstrumentor:
    """Instrumentador semantico de metricas de negocio para trading quantitativo."""

    def __init__(self, service_name: str = "aether_quantum_engine") -> None:
        """Inicializa medidores compativeis com OpenTelemetry e buffers locais."""
        self._service_name = service_name
        self._current_balance = self._session_start_balance = self._session_target_win = 0.0
        self._total_pnl = self._high_water_mark = self._max_drawdown_pct = 0.0
        self._session_start_time: float = 0.0
        self._session_stop_win_time: float | None = None
        self._active_contracts_count: int = 0
        self._recent_probs, self._recent_outcomes = [], []
        self._recent_directions: list[str] = []
        self._contract_counts: dict[tuple[str, str, str], int] = {}
        self._contract_predictions: dict[int, float] = {}
        self._indicator_contracts: dict[int, tuple[str, float, float | None, int]] = {}
        self._gate_verdicts: dict[tuple[str, str, str], int] = {}
        self._radar: dict[str, dict[str, float | None]] = {}
        self.runtime = RuntimeTelemetryState()
        self._meter = None
        self._otel_cycle_counter = None
        self._otel_latency_histogram = None
        if _OTEL_SDK_AVAILABLE and otel_metrics is not None:
            try:
                self._meter = otel_metrics.get_meter(self._service_name)
                self._otel_cycle_counter = self._meter.create_counter("aether.cycle.verdicts")
                self._otel_latency_histogram = self._meter.create_histogram("aether.cycle.duration_ms")
            except Exception:
                self._meter = None

    @staticmethod
    def is_otel_sdk_available() -> bool:
        """Indica se a biblioteca oficial OpenTelemetry Metrics esta instalada."""
        return _OTEL_SDK_AVAILABLE

    def set_session_targets(self, start_balance: float, target_win: float) -> None:
        """Define o saldo de abertura e a meta de stop win financeiro da sessao."""
        self._session_start_balance, self._session_target_win = float(start_balance), float(target_win)
        self._session_start_time, self._session_stop_win_time = time.time(), None
        if self._current_balance <= 0.0 and self._session_start_balance > 0.0:
            self.update_balance(self._session_start_balance)

    def mark_stop_win(self) -> None:
        """Fixa o instante em que a meta da sessao foi alcancada."""
        self.runtime.stop_win_reached = True
        if self._session_stop_win_time is None:
            self._session_stop_win_time = time.time()

    def session_uptime_seconds(self) -> float:
        """Retorna o tempo decorrido da sessao do bot em segundos."""
        if self._session_start_time <= 0.0:
            return 0.0
        end = self._session_stop_win_time if self._session_stop_win_time is not None else time.time()
        return max(0.0, end - self._session_start_time)

    def update_active_contracts_count(self, count: int) -> None:
        """Atualiza contagem instantanea de contratos em aberto no broker."""
        self._active_contracts_count = max(0, int(count))

    def update_balance(self, balance_usd: float) -> None:
        """Atualiza a banca operacional e recalcula o drawdown instantaneo."""
        val = float(balance_usd)
        self._current_balance = val
        self._high_water_mark = max(self._high_water_mark, val)
        if self._high_water_mark > 0.0:
            dd = (self._high_water_mark - val) / self._high_water_mark * 100.0
            self._max_drawdown_pct = max(self._max_drawdown_pct, dd)
        profit = val - self._session_start_balance if self._session_start_balance > 0.0 else self._total_pnl
        if self._session_target_win > 0.0 and profit >= self._session_target_win:
            self.mark_stop_win()

    def record_cycle(self, symbol: str, *, is_execution: bool, reason: str = "ok", duration_ms: float = 0.0) -> None:
        """Registra automaticamente conclusao do ciclo com veredito de gates e metricas OTel."""
        verdict = "EXEC" if is_execution else "SKIP"
        clean_reason = str(reason).split("(", 1)[0].strip() or "ok"
        key = (str(symbol), verdict, clean_reason)
        self._gate_verdicts[key] = self._gate_verdicts.get(key, 0) + 1
        if self._otel_cycle_counter is not None:
            self._otel_cycle_counter.add(1, {"symbol": str(symbol), "verdict": verdict, "reason": clean_reason})
        if self._otel_latency_histogram is not None and duration_ms > 0.0:
            self._otel_latency_histogram.record(float(duration_ms), {"symbol": str(symbol)})

    def record_inference_radar(
        self,
        symbol: str,
        *,
        prob: float = 0.5,
        cal: float = 0.5,
        margin: float = 0.0,
        edge: float = 0.0,
        conviction: float = 0.0,
        p_loss: float = 0.5,
        p_eff: float = 0.5,
        is_flip: bool = False,
        anti_trend_lock: bool = False,
        direction: str = "FLAT",
        stake_usd: float = 0.0,
        stake: float | None = None,
        metrics: dict | None = None,
    ) -> None:
        """Armazena snapshot inferencial e de risco do ultimo ciclo para o radar Grafana."""
        if metrics is not None:
            prob = float(metrics.get("raw_prob", metrics.get("prob", prob)))
            cal_raw = metrics.get("calibrated_prob", metrics.get("cal"))
            cal = float(cal_raw) if cal_raw is not None else None
            margin = float(
                metrics.get("directional_margin", metrics.get("margin", abs(cal - 0.5) if cal is not None else margin))
            )
            edge_raw = metrics.get(
                "quote_edge",
                metrics.get(
                    "cal_side_edge",
                    metrics.get("predicted_payoff_edge", metrics.get("payoff_edge", metrics.get("edge"))),
                ),
            )
            edge = float(edge_raw) if edge_raw is not None else None
            conviction = float(metrics.get("conviction", conviction))
            p_loss = float(metrics.get("loss_clf_p_loss", metrics.get("p_loss", p_loss)))
            p_eff_raw = metrics.get("loss_clf_p_eff", metrics.get("p_eff"))
            p_eff = float(p_eff_raw) if p_eff_raw is not None else None
            is_flip = bool(metrics.get("loss_clf_flip", metrics.get("is_flip", is_flip)))
            anti_trend_lock = bool(
                metrics.get("anti_trend_lock_active", metrics.get("anti_trend_lock", anti_trend_lock))
            )
        if stake is not None:
            stake_usd = float(stake)

        dir_upper = str(direction).upper()
        dir_val = 1.0 if dir_upper == "CALL" else (-1.0 if dir_upper == "PUT" else 0.0)
        self._radar[str(symbol)] = {
            "prob": float(prob),
            "cal": float(cal) if cal is not None else None,
            "margin": float(margin),
            "edge": float(edge) if edge is not None else None,
            "conviction": float(conviction),
            "p_loss": float(p_loss),
            "p_eff": float(p_eff) if p_eff is not None else None,
            "is_flip": 1.0 if is_flip else 0.0,
            "anti_trend_lock": 1.0 if anti_trend_lock else 0.0,
            "direction_num": dir_val,
            "stake_usd": float(stake_usd),
        }

    def track_contract_probability(self, contract_id: int, probability: float) -> None:
        """Associa P(WIN) do lado comprado ao contrato confirmado."""
        value = float(probability)
        if math.isfinite(value) and 0.0 <= value <= 1.0:
            self._contract_predictions[int(contract_id)] = value

    def record_indicator_trade(self, contract_id: int, symbol: str, direction: str, metrics: dict) -> None:
        """Expõe somente contratos comprados com consenso aprovado e vela identificada."""
        version = metrics.get("indicator_model_version")
        probability = metrics.get("indicator_call_probability")
        epoch = metrics.get("indicator_candle_epoch")
        if not version or epoch is None or direction not in ("CALL", "PUT"):
            return
        self._indicator_contracts[int(contract_id)] = (
            str(symbol),
            1.0 if direction == "CALL" else -1.0,
            float(probability) if probability is not None else None,
            int(epoch),
        )

    def record_trade(
        self,
        symbol: str = "1HZ75V",
        direction: str = "CALL",
        *,
        is_win: bool | None = None,
        won: bool | None = None,
        profit_usd: float | None = None,
        profit: float | None = None,
        predicted_prob: float | None = None,
        stake: float = 0.0,
        contract_id: int | None = None,
    ) -> None:
        """Registra liquidacao contratual atualizando PnL e Brier Score de negocio."""
        _ = stake
        win = is_win if is_win is not None else (won if won is not None else True)
        pnl = float(profit_usd if profit_usd is not None else (profit if profit is not None else 0.0))
        outcome = "WIN" if win else "LOSS"
        dir_name = str(direction).upper()
        sym_name = str(symbol)
        key = (sym_name, dir_name, outcome)
        self._contract_counts[key] = self._contract_counts.get(key, 0) + 1

        self._total_pnl += pnl
        self.update_balance(self._current_balance + pnl)

        tracked = self._contract_predictions.pop(int(contract_id), None) if contract_id is not None else None
        if contract_id is not None:
            self._indicator_contracts.pop(int(contract_id), None)
        sample = predicted_prob if predicted_prob is not None else tracked
        if sample is not None and math.isfinite(float(sample)) and 0.0 <= float(sample) <= 1.0:
            self._recent_probs.append(float(sample))
            self._recent_outcomes.append(1 if win else 0)
            self._recent_directions.append(dir_name)
            if len(self._recent_outcomes) > 50:
                self._recent_probs.pop(0)
                self._recent_outcomes.pop(0)
                self._recent_directions.pop(0)

    def compute_rolling_brier_score(self) -> float | None:
        """Calcula o Brier Score de calibracao sobre os ultimos 50 contratos."""
        if not self._recent_outcomes:
            return None
        sq_errors = [(p - y) ** 2 for p, y in zip(self._recent_probs, self._recent_outcomes, strict=False)]
        return float(sum(sq_errors) / len(sq_errors))

    def compute_rolling_ece(self, bins: int = 10) -> float | None:
        """Calcula o Expected Calibration Error (ECE) sobre os ultimos 50 contratos."""
        n = len(self._recent_outcomes)
        if not n:
            return None
        ece = 0.0
        for idx in range(bins):
            lo, hi = idx / bins, (idx + 1) / bins
            members = [
                i for i, p in enumerate(self._recent_probs) if (lo <= p <= hi if idx == bins - 1 else lo <= p < hi)
            ]
            if members:
                acc = sum(self._recent_outcomes[i] for i in members) / len(members)
                conf = sum(self._recent_probs[i] for i in members) / len(members)
                ece += (len(members) / n) * abs(acc - conf)
        return float(ece)

    def compute_win_rate_zscore(self) -> float | None:
        """Calcula Z-score do win rate observado vs media das probabilidades previstas."""
        n = len(self._recent_outcomes)
        if not n:
            return None
        p_bar = min(1.0 - 1e-6, max(1e-6, sum(self._recent_probs) / n))
        obs = sum(self._recent_outcomes) / n
        se = math.sqrt(p_bar * (1.0 - p_bar) / n)
        return float((obs - p_bar) / se)

    def compute_predicted_call_fraction(self) -> float | None:
        """Retorna proporcao de entradas CALL nos ultimos 50 contratos."""
        n = len(self._recent_directions)
        if not n:
            return None
        return float(sum(1 for d in self._recent_directions if d == "CALL") / n)

    def is_calibration_drift_alert(self) -> bool:
        """Dispara alerta quando ha colapso de classe ou degradacao severa de calibracao."""
        if len(self._recent_outcomes) < 20:
            return False
        brier = self.compute_rolling_brier_score()
        z_wr = self.compute_win_rate_zscore()
        call_frac = self.compute_predicted_call_fraction()
        return bool(
            (brier is not None and brier > 0.27)
            or (z_wr is not None and z_wr < -2.5)
            or (call_frac is not None and (call_frac < 0.30 or call_frac > 0.70))
        )

    def format_prometheus_metrics(self) -> str:
        """Serializa todas as metricas de negocio no formato OpenMetrics com labels semanticos."""
        return format_business_prometheus_metrics(self)


OtelBusinessInstrumentor = BusinessMetricsInstrumentor
