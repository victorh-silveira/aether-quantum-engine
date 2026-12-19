"""Assinatura temporal para detectar fechamento e invalidar o cache."""

from __future__ import annotations

import time
from typing import Any


DEFAULT_SIGNATURE_BOUNDARY_SECONDS = 180

__all__ = [
    "at_m5_open_window",
    "at_signature_boundary",
    "get_data_state_signature",
    "m1_boundary_epoch",
    "m5_boundary_epoch",
    "resolve_signature_boundary_seconds",
    "seconds_until_next_signature_boundary",
]


def _resolve_now(now: float | None, orch: Any = None) -> float:
    """Resolve instante de referencia para fronteira temporal ancorado ao broker com fallback ao relogio."""
    if now is not None:
        return float(now)
    if orch is not None:
        stream = getattr(orch, "stream", None)
        tick_buf = getattr(stream, "tick_buffer", None)
        symbols = getattr(orch, "symbols", [])
        if tick_buf is not None and symbols:
            get_epoch = getattr(tick_buf, "latest_tick_epoch", None)
            if callable(get_epoch):
                for sym in symbols:
                    tick_epoch = get_epoch(sym)
                    if tick_epoch is not None and tick_epoch > 0:
                        local_now = time.time()
                        if abs(local_now - tick_epoch) <= 30.0:
                            return float(tick_epoch)
        last_epoch = float(getattr(orch, "_last_epoch", 0.0) or 0.0)
        if last_epoch > 0:
            local_now = time.time()
            if abs(local_now - last_epoch) <= 30.0:
                return float(last_epoch)
    return time.time()


def _orchestrator_cfg(orch: Any) -> dict:
    """Retorna bloco orchestrator da configuracao quando disponivel."""
    config = getattr(orch, "config", None)
    if not isinstance(config, dict):
        return {}
    chunk = config.get("orchestrator")
    return chunk if isinstance(chunk, dict) else {}


def resolve_signature_boundary_seconds(orch: Any) -> int:
    """Le fronteira de assinatura em segundos (padrao M3 = 180s)."""
    cfg = getattr(orch, "config", {})
    if isinstance(cfg, dict):
        if cfg.get("data_handler", {}).get("micro_granularity") == 60:
            return 60
        pb = cfg.get("pullback_strategy")
        if isinstance(pb, dict) and pb.get("enabled") and pb.get("period_seconds"):
            try:
                return max(15, int(pb["period_seconds"]))
            except (TypeError, ValueError):
                pass
    orchestrator = _orchestrator_cfg(orch)
    if not orchestrator:
        return DEFAULT_SIGNATURE_BOUNDARY_SECONDS
    raw = orchestrator.get("signature_boundary_seconds")
    if raw is not None:
        try:
            return max(15, int(raw))
        except (TypeError, ValueError):
            pass
    cadence = orchestrator.get("cycle_interval_seconds")
    if cadence is not None:
        try:
            cadence_int = int(cadence)
            if cadence_int >= 15:
                return cadence_int
        except (TypeError, ValueError):
            pass
    return DEFAULT_SIGNATURE_BOUNDARY_SECONDS


def seconds_until_next_signature_boundary(orch: Any, *, now: float | None = None) -> float:
    """Calcula segundos restantes ate a proxima fronteira de assinatura (multiplo de boundary; SSOT 120s M2)."""
    boundary = resolve_signature_boundary_seconds(orch)
    now_ts = _resolve_now(now, orch=orch)
    offset = now_ts % boundary
    if offset == 0.0:
        return 0.0
    return max(0.0, float(boundary - offset))


def at_signature_boundary(orch: Any, *, now: float | None = None, tolerance: float = 1.0) -> bool:
    """True quando o instante corrente esta sobre a fronteira temporal configurada."""
    boundary = resolve_signature_boundary_seconds(orch)
    now_ts = _resolve_now(now, orch=orch)
    epoch = int(now_ts)
    offset = epoch % boundary
    tol = max(0.0, float(tolerance))
    return offset <= tol or offset >= max(0, boundary - tol)


def at_m5_open_window(orch: Any, *, now: float | None = None, tolerance: float = 20.0) -> bool:
    """True apenas nos primeiros `tolerance` segundos apos a abertura da vela (multiplo de boundary)."""
    boundary = resolve_signature_boundary_seconds(orch)
    now_ts = _resolve_now(now, orch=orch)
    local_now = time.time() if now is None else float(now)
    local_offset = local_now % boundary
    if local_offset >= boundary - 3.0:
        return False
    offset = int(now_ts) % boundary
    tol = max(1.0, float(tolerance))
    return float(offset) <= tol and float(local_offset) <= tol


def m5_boundary_epoch(orch: Any, *, now: float | None = None) -> int:
    """Retorna epoch Unix truncado na fronteira operacional configurada."""
    boundary = resolve_signature_boundary_seconds(orch)
    now_ts = _resolve_now(now, orch=orch)
    clock_boundary = int(now_ts // boundary) * boundary
    anchor_epoch = int(getattr(orch, "_last_epoch", 0) or 0)
    if anchor_epoch > 0:
        anchor_boundary = int(anchor_epoch // boundary) * boundary
        return max(clock_boundary, anchor_boundary)
    return clock_boundary


def m1_boundary_epoch(orch: Any, *, now: float | None = None) -> int:
    """Alias legado de m5_boundary_epoch para compatibilidade de imports."""
    return m5_boundary_epoch(orch, now=now)


def _last_candle_epoch(candles: list) -> int | None:
    """Extrai epoch do ultimo candle fechado em uma serie OHLC."""
    if not candles:
        return None
    return int(candles[-1].epoch)


def get_data_state_signature(orch: Any, *, now: float | None = None) -> str:
    """Monta assinatura de mercado com a fronteira e os horizontes dos buffers."""
    stream = getattr(orch, "stream", None)
    if stream is None:
        return ""
    boundary = m5_boundary_epoch(orch, now=now)
    micro_parts: list[str] = []
    macro_parts: list[str] = []
    for sym in getattr(orch, "symbols", []):
        micro_hist = getattr(stream, "micro_candles", {}).get(sym, [])
        micro_epoch = _last_candle_epoch(micro_hist)
        if micro_epoch is not None:
            micro_parts.append(f"{sym}@{micro_epoch}")
        macro_store = getattr(stream, "macro_candles", None)
        if macro_store is None:
            macro_store = getattr(stream, "candles", {})
        macro_hist = macro_store.get(sym, []) if isinstance(macro_store, dict) else []
        macro_epoch = _last_candle_epoch(macro_hist)
        if macro_epoch is not None:
            macro_parts.append(f"{sym}@{macro_epoch}")
    micro_sig = "|".join(micro_parts)
    macro_sig = "|".join(macro_parts)
    if not micro_sig and not macro_sig:
        return ""
    if resolve_signature_boundary_seconds(orch) == 60:
        macro_period = getattr(stream, "macro_granularity", 86400)
        return f"m1b:{boundary};m1:{micro_sig};p{macro_period}:{macro_sig}"
    return f"m5b:{boundary};m5:{micro_sig};m15:{macro_sig}"
