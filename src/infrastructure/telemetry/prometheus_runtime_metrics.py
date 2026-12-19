"""Estado e renderizacao de metricas operacionais e SRE Prometheus."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RuntimeTelemetryState:
    """Acumula latencia Laya, VRAM, event loop lag, skips, RTT Deriv e payout real."""

    last_cycle_duration_seconds: float | None = None
    last_history_sync_seconds: float | None = None
    stop_win_reached: bool = False
    laya_signal_period_seconds: int | None = None
    laya_inference_latency_ms: float | None = None
    laya_context_tokens: int | None = None
    laya_context_dropped_total: int = 0
    gpu_vram_free_bytes: int | None = None
    gpu_vram_total_bytes: int | None = None
    last_spot_slippage_atr: float | None = None
    spot_slippage_vetos_total: int = 0
    event_loop_lag_ms: float | None = None
    last_trace_id: str | None = None
    laya_trace_events_total: int = 0
    ws_reconnects_total: int = 0
    infra_health: dict[str, bool] = field(default_factory=dict)
    cycle_skips: dict[str, int] = field(default_factory=dict)
    deriv_rtt_ms: dict[str, float] = field(default_factory=dict)
    deriv_errors: dict[str, int] = field(default_factory=dict)
    quote_payout_rate: dict[str, float] = field(default_factory=dict)
    quote_breakeven_prob: dict[str, float] = field(default_factory=dict)

    def record_cycle_duration(self, duration_seconds: float) -> None:
        """Atualiza duracao do ultimo ciclo de avaliacao/execucao."""
        self.last_cycle_duration_seconds = max(0.0, float(duration_seconds))

    def record_laya_inference(
        self,
        latency_ms: float,
        tokens: int = 0,
        dropped: int = 0,
        *,
        trace_id: str | None = None,
        period_seconds: int | None = None,
    ) -> None:
        """Registra latencia da inferencia Laya CUDA, tokens do contexto e trace_id."""
        if period_seconds is not None:
            self.laya_signal_period_seconds = period_seconds
        self.laya_inference_latency_ms = max(0.0, float(latency_ms))
        self.laya_context_tokens = max(0, int(tokens))
        self.laya_context_dropped_total += max(0, int(dropped))
        if trace_id:
            self.last_trace_id = str(trace_id)
            self.laya_trace_events_total += 1

    def record_gpu_vram(self, free_bytes: int, total_bytes: int) -> None:
        """Atualiza leitura de VRAM livre e total da GPU CUDA."""
        self.gpu_vram_free_bytes = max(0, int(free_bytes))
        self.gpu_vram_total_bytes = max(0, int(total_bytes))

    def record_spot_slippage(self, slippage_atr: float, *, vetoed: bool = False) -> None:
        """Registra derrapagem observada em ATR e eventuais vetos pre-compra."""
        self.last_spot_slippage_atr = float(slippage_atr)
        if vetoed:
            self.spot_slippage_vetos_total += 1

    def record_event_loop_lag(self, lag_ms: float) -> None:
        """Registra atraso instantaneo do event loop asyncio em milissegundos."""
        self.event_loop_lag_ms = max(0.0, float(lag_ms))

    def record_ws_reconnect(self) -> None:
        """Incrementa contador de reconexoes WebSocket Deriv."""
        self.ws_reconnects_total += 1

    def record_infra_health(self, dependency: str, *, ok: bool) -> None:
        """Atualiza estado de saude de dependencia externa (redis, timescaledb, minio, tempo)."""
        self.infra_health[str(dependency or "unknown")] = bool(ok)

    def record_cycle_skip(self, reason: str) -> None:
        """Incrementa contador de ciclo ignorado por guarda operacional."""
        key = str(reason or "unknown")
        self.cycle_skips[key] = int(self.cycle_skips.get(key, 0)) + 1

    def record_deriv_rtt(self, method: str, rtt_ms: float, *, ok: bool = True) -> None:
        """Registra latencia da API Deriv e eventuais falhas por metodo."""
        key = str(method or "unknown")
        self.deriv_rtt_ms[key] = max(0.0, float(rtt_ms))
        if not ok:
            self.deriv_errors[key] = int(self.deriv_errors.get(key, 0)) + 1

    def record_quote_payout(self, symbol: str, price: float, payout: float) -> None:
        """Registra retorno liquido percentual e break-even implicito observados na corretora."""
        if price <= 0.0 or payout <= price:
            return
        sym = str(symbol)
        self.quote_payout_rate[sym] = (float(payout) - float(price)) / float(price)
        self.quote_breakeven_prob[sym] = float(price) / float(payout)

    def _render_sre_lines(self) -> list[str]:
        """Serializa metricas SRE, Laya CUDA e execucao."""
        lines: list[str] = []
        if self.laya_signal_period_seconds is not None:
            lines.append("# TYPE aether_laya_signal_period_seconds gauge")
            lines.append(f"aether_laya_signal_period_seconds {self.laya_signal_period_seconds}")
        if self.laya_inference_latency_ms is not None:
            lines.append("# TYPE aether_laya_inference_latency_ms gauge")
            lines.append(f"aether_laya_inference_latency_ms {self.laya_inference_latency_ms:.3f}")
        if self.laya_context_tokens is not None:
            lines.append("# TYPE aether_laya_context_tokens gauge")
            lines.append(f"aether_laya_context_tokens {self.laya_context_tokens}")
            lines.append("# TYPE aether_laya_context_dropped_total counter")
            lines.append(f"aether_laya_context_dropped_total {self.laya_context_dropped_total}")
        if self.gpu_vram_free_bytes is not None and self.gpu_vram_total_bytes is not None:
            lines.append("# TYPE aether_gpu_vram_free_bytes gauge")
            lines.append(f"aether_gpu_vram_free_bytes {self.gpu_vram_free_bytes}")
            lines.append("# TYPE aether_gpu_vram_total_bytes gauge")
            lines.append(f"aether_gpu_vram_total_bytes {self.gpu_vram_total_bytes}")
        if self.last_spot_slippage_atr is not None:
            lines.append("# TYPE aether_exec_spot_slippage_atr gauge")
            lines.append(f"aether_exec_spot_slippage_atr {self.last_spot_slippage_atr:.4f}")
        lines.append("# TYPE aether_exec_spot_slippage_vetos_total counter")
        lines.append(f"aether_exec_spot_slippage_vetos_total {self.spot_slippage_vetos_total}")
        if self.event_loop_lag_ms is not None:
            lines.append("# TYPE aether_sre_event_loop_lag_ms gauge")
            lines.append(f"aether_sre_event_loop_lag_ms {self.event_loop_lag_ms:.3f}")
        lines.append("# TYPE aether_deriv_ws_reconnects_total counter")
        lines.append(f"aether_deriv_ws_reconnects_total {self.ws_reconnects_total}")
        if self.infra_health:
            lines.append("# TYPE aether_infra_dependency_up gauge")
            for dep, ok in sorted(self.infra_health.items()):
                lines.append(f'aether_infra_dependency_up{{dependency="{dep}"}} {int(ok)}')
        return lines

    def render_prometheus_lines(self) -> list[str]:
        """Formata linhas Prometheus com nome, tipo e labels padrao Aether."""
        lines = [
            "# TYPE aether_session_stop_win_reached gauge",
            f"aether_session_stop_win_reached {int(self.stop_win_reached)}",
        ]
        if self.last_cycle_duration_seconds is not None:
            lines.append("# TYPE aether_cycle_duration_seconds gauge")
            lines.append(f"aether_cycle_duration_seconds {self.last_cycle_duration_seconds:.6f}")
        if self.last_history_sync_seconds is not None:
            lines.append("# TYPE aether_history_sync_duration_seconds gauge")
            lines.append(f"aether_history_sync_duration_seconds {self.last_history_sync_seconds:.3f}")
        lines.extend(self._render_sre_lines())
        if self.cycle_skips:
            lines.append("# TYPE aether_cycle_skips_total counter")
            for reason, total in sorted(self.cycle_skips.items()):
                lines.append(f'aether_cycle_skips_total{{reason="{reason}"}} {total}')
        if self.deriv_rtt_ms:
            lines.append("# TYPE aether_deriv_ws_rtt_ms gauge")
            for method, rtt_ms in sorted(self.deriv_rtt_ms.items()):
                lines.append(f'aether_deriv_ws_rtt_ms{{method="{method}"}} {rtt_ms:.3f}')
        if self.deriv_errors:
            lines.append("# TYPE aether_deriv_ws_errors_total counter")
            for method, total in sorted(self.deriv_errors.items()):
                lines.append(f'aether_deriv_ws_errors_total{{method="{method}"}} {total}')
        if self.quote_payout_rate:
            lines.append("# TYPE aether_quote_observed_payout_rate gauge")
            lines.append("# TYPE aether_quote_observed_breakeven_prob gauge")
            for sym in sorted(self.quote_payout_rate):
                lines.append(f'aether_quote_observed_payout_rate{{symbol="{sym}"}} {self.quote_payout_rate[sym]:.6f}')
                lines.append(
                    f'aether_quote_observed_breakeven_prob{{symbol="{sym}"}} {self.quote_breakeven_prob[sym]:.6f}'
                )
        return lines
