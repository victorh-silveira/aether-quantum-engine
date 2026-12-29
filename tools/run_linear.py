"""Executor CLI do motor linear Deriv MT5 / Paper 100% Laya System 1."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from src.application.services.linear_runner import LinearExecutionService
from src.domain.decision.linear_gates import LinearGateConfig
from src.domain.decision.linear_logl2_policy import LinearLogL2Model
from src.domain.models.linear_order import LinearPosition
from src.domain.models.market_data import Candle
from src.infrastructure.brokers import MT5LinearBrokerAdapter, PaperLinearBrokerAdapter
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter
from tools.train_mt5_forex import fetch_candles, fetch_candles_mt5


_SYMBOL_TP_BPS: dict[str, float] = {
    "EURUSD": 28.5,
    "USDCHF": 37.5,
    "EURGBP": 24.0,
    "CADCHF": 34.5,
    "CHFJPY": 36.6,
    "GBPCHF": 32.7,
    "AUDCHF": 60.9,
}


def _parse_symbols(symbols_csv: str, fallback_symbol: str) -> list[str]:
    """Extrai lista unica de simbolos mantendo ordem de declaracao."""
    items = [s.strip() for s in symbols_csv.split(",") if s.strip()]
    return list(dict.fromkeys(items or [fallback_symbol]))


def _resolve_symbol_model(symbol: str, fallback_path: str) -> LinearLogL2Model | None:
    """Carrega modelo especifico H1 do simbolo ou usa o caminho padrao."""
    candidate = Path("config/models") / f"mt5_{symbol.lower()}_h1_v1.json"
    if candidate.exists():
        return LinearLogL2Model.from_dict(json.loads(candidate.read_text(encoding="utf-8")))
    return _load_consensus_model(fallback_path)


def _build_shared_broker(broker_kind: str, default_price: float) -> MT5LinearBrokerAdapter | PaperLinearBrokerAdapter:
    """Instancia broker unico compartilhado entre os ativos simultaneos."""
    if broker_kind == "mt5":
        return MT5LinearBrokerAdapter()
    return PaperLinearBrokerAdapter(default_price=default_price, spread_bps=0.5)


async def _load_candles(symbol: str, granularity: int, broker_kind: str, target: int = 250) -> list[Candle]:
    """Carrega velas fechadas do MT5 local ou faz fallback para WSS."""
    _ = broker_kind
    mt5_candles = fetch_candles_mt5(symbol=symbol, granularity=granularity, target=target)
    if len(mt5_candles) >= 60:
        return mt5_candles
    return await fetch_candles(symbol=symbol, granularity=granularity, target=target)


def _load_consensus_model(path_str: str) -> LinearLogL2Model | None:
    """Carrega modelo LogL2 de consenso quando habilitado."""
    clean = path_str.strip()
    if not clean or clean.lower() == "none":
        return None
    return LinearLogL2Model.from_dict(json.loads(Path(clean).read_text(encoding="utf-8")))


def _build_decider(settings: dict[str, Any]) -> LayaDecisionAdapter:
    """Instancia LayaDecisionAdapter a partir do SSOT config/settings.json."""
    laya_cfg = settings.get("laya") if isinstance(settings.get("laya"), dict) else {}
    return LayaDecisionAdapter(
        model_id=str(laya_cfg.get("model_id", "convaiinnovations/laya")),
        device=str(laya_cfg.get("device", "auto")),
        context_candles=int(laya_cfg.get("context_candles", 6)),
        revision=laya_cfg.get("model_revision"),
        entry_window_seconds=float(laya_cfg.get("entry_window_seconds", 15.0)),
    )


def _build_service(
    broker: MT5LinearBrokerAdapter | PaperLinearBrokerAdapter,
    decider: LayaDecisionAdapter,
    settings: dict[str, Any],
    *,
    symbol: str,
    granularity_seconds: int,
    last_close: float,
    risk_pct: float,
    take_profit_bps: float,
    stop_loss_bps: float,
    daily_target_pct: float,
    base_profit_pct: float,
    recovery_mode: str,
    consensus_model: LinearLogL2Model | None,
    gate_config: LinearGateConfig,
    tp_atr_mult: float = 0.0,
    sl_atr_mult: float = 0.0,
) -> LinearExecutionService:
    """Instancia servico linear conduzido pelo Laya compartilhando o broker."""
    if isinstance(broker, PaperLinearBrokerAdapter):
        broker.set_mid_price(symbol, last_close)
    return LinearExecutionService(
        broker,
        decider,
        symbol=symbol,
        settings=settings,
        granularity_seconds=granularity_seconds,
        risk_pct=risk_pct,
        take_profit_bps=take_profit_bps,
        stop_loss_bps=stop_loss_bps,
        daily_target_pct=daily_target_pct,
        base_profit_pct=base_profit_pct,
        recovery_mode=recovery_mode,
        consensus_model=consensus_model,
        gate_config=gate_config,
        tp_atr_mult=tp_atr_mult,
        sl_atr_mult=sl_atr_mult,
    )


async def run_linear_once(
    settings_path: Path,
    *,
    symbol: str = "EURUSD",
    symbols: list[str] | None = None,
    granularity_seconds: int = 86400,
    broker_kind: str = "mt5",
    risk_pct: float = 0.05,
    take_profit_bps: float = 30.0,
    stop_loss_bps: float = 15.0,
    daily_target_pct: float = 0.10,
    base_profit_pct: float = 0.02,
    recovery_mode: str = "anti_martingale",
    consensus_model_path: str = "config/models/mt5_eurusd_h1_v1.json",
    gate_config: LinearGateConfig | None = None,
    candle_window: int = 250,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.0,
) -> int:
    """Executa um ciclo imediato a mercado via Laya para um ou mais ativos."""
    sym_list = symbols or [symbol]
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    decider = _build_decider(settings)
    await decider.warmup(settings)
    broker = _build_shared_broker(broker_kind, 150.0)
    k = len(sym_list)
    per_risk = risk_pct / k
    per_base = base_profit_pct / k
    active_gates = gate_config or LinearGateConfig()
    for sym in sym_list:
        candles = await _load_candles(sym, granularity_seconds, broker_kind, target=candle_window)
        last_close = float(candles[-1].close) if candles else 150.0
        tp_sym = _SYMBOL_TP_BPS.get(sym, take_profit_bps) if k > 1 else take_profit_bps
        sl_sym = round(tp_sym * 0.5, 1) if k > 1 and stop_loss_bps > 0.0 else stop_loss_bps
        model_sym = (
            _resolve_symbol_model(sym, consensus_model_path) if k > 1 else _load_consensus_model(consensus_model_path)
        )
        service = _build_service(
            broker,
            decider,
            settings,
            symbol=sym,
            granularity_seconds=granularity_seconds,
            last_close=last_close,
            risk_pct=per_risk,
            take_profit_bps=tp_sym,
            stop_loss_bps=sl_sym,
            daily_target_pct=daily_target_pct,
            base_profit_pct=per_base,
            recovery_mode=recovery_mode,
            consensus_model=model_sym,
            gate_config=active_gates,
            tp_atr_mult=tp_atr_mult,
            sl_atr_mult=sl_atr_mult,
        )
        pos = await service.evaluate_and_execute(candles)
        if pos is not None and broker_kind == "paper":
            await service.settle_position(pos, reason="paper_smoke")
    return 0


async def run_linear_loop(
    settings_path: Path,
    *,
    symbol: str = "EURUSD",
    symbols: list[str] | None = None,
    granularity_seconds: int = 86400,
    broker_kind: str = "mt5",
    risk_pct: float = 0.05,
    take_profit_bps: float = 30.0,
    stop_loss_bps: float = 15.0,
    daily_target_pct: float = 0.10,
    base_profit_pct: float = 0.02,
    recovery_mode: str = "anti_martingale",
    consensus_model_path: str = "config/models/mt5_eurusd_h1_v1.json",
    gate_config: LinearGateConfig | None = None,
    candle_window: int = 250,
    poll_seconds: int = 300,
    monitor_interval_seconds: int = 5,
    max_hold_hours: float = 360.0,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.0,
) -> int:
    """Executa multi-ativos em paralelo respeitando teto global de 5% e Stop-Win."""
    logger = logging.getLogger("AETH")
    sym_list = symbols or [symbol]
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    decider = _build_decider(settings)
    await decider.warmup(settings)
    broker = _build_shared_broker(broker_kind, 150.0)
    granularity = max(60, int(granularity_seconds))
    poll_wait = max(5, int(poll_seconds))
    mon_step = max(1, int(monitor_interval_seconds))
    max_hold = 1 if broker_kind == "paper" else max(1, int(max_hold_hours * 3600) - 5)
    k = len(sym_list)
    per_risk = risk_pct / k
    per_base = base_profit_pct / k
    active_gates = gate_config or LinearGateConfig()
    services: dict[str, LinearExecutionService] = {}
    open_positions: dict[str, tuple[LinearPosition, float]] = {}
    session_initial: float | None = None
    try:
        while True:
            bal = await broker.get_balance()
            if session_initial is None:
                session_initial = bal
            if bal >= session_initial * (1.0 + daily_target_pct):
                logger.info(
                    "[c-|%s] STOP_WIN | meta=+%.2f%% atingida | banca=$%.2f", sym_list[0], daily_target_pct * 100.0, bal
                )
                break
            for sym in sym_list:
                if sym in open_positions:
                    continue
                candles = await _load_candles(sym, granularity, broker_kind, target=candle_window)
                last_close = float(candles[-1].close) if candles else 150.0
                if sym not in services:
                    tp_sym = _SYMBOL_TP_BPS.get(sym, take_profit_bps) if k > 1 else take_profit_bps
                    sl_sym = round(tp_sym * 0.5, 1) if k > 1 and stop_loss_bps > 0.0 else stop_loss_bps
                    model_sym = (
                        _resolve_symbol_model(sym, consensus_model_path)
                        if k > 1
                        else _load_consensus_model(consensus_model_path)
                    )
                    services[sym] = _build_service(
                        broker,
                        decider,
                        settings,
                        symbol=sym,
                        granularity_seconds=granularity,
                        last_close=last_close,
                        risk_pct=per_risk,
                        take_profit_bps=tp_sym,
                        stop_loss_bps=sl_sym,
                        daily_target_pct=daily_target_pct,
                        base_profit_pct=per_base,
                        recovery_mode=recovery_mode,
                        consensus_model=model_sym,
                        gate_config=active_gates,
                        tp_atr_mult=tp_atr_mult,
                        sl_atr_mult=sl_atr_mult,
                    )
                pos = await services[sym].evaluate_and_execute(candles)
                if pos is not None:
                    open_positions[sym] = (pos, time.monotonic())
            if open_positions and broker_kind == "paper":
                for sym, (pos, _) in list(open_positions.items()):
                    await services[sym].settle_position(pos, reason="paper_smoke")
                    open_positions.pop(sym, None)
                continue
            if open_positions:
                secs_to_bar = granularity - (int(time.time()) % granularity) + 2
                window_wait = min(poll_wait, secs_to_bar)
                elapsed_win = 0
                while elapsed_win < window_wait and open_positions:
                    step = min(mon_step, window_wait - elapsed_win)
                    await asyncio.sleep(step)
                    elapsed_win += step
                    now_m = time.monotonic()
                    for sym, (pos, opened_m) in list(open_positions.items()):
                        if not await broker.has_open_position(pos.position_id) or (now_m - opened_m) >= max_hold:
                            closed = await broker.has_open_position(pos.position_id)
                            reason = f"horizon_{int(max_hold_hours)}h" if closed else "tp_ou_sl_mt5"
                            await services[sym].settle_position(pos, reason=reason)
                            open_positions.pop(sym, None)
                continue
            secs_to_bar = granularity - (int(time.time()) % granularity) + 2
            wait_s = max(poll_wait, 1) if broker_kind == "paper" else min(poll_wait, secs_to_bar)
            logger.info("[c-|%s] WAIT     | pooling mercado 5m | proximo_check=%ds", sym_list[0], wait_s)
            await asyncio.sleep(wait_s)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("[c-|%s] STOP     | encerramento_gracioso", sym_list[0])
    return 0


_END_CYCLE_MARKERS = (" STATS    |", " SKIP     |", " CAP      |")


class _SectionFormatter(logging.Formatter):
    """Delimita inicio e fim de cada ciclo sem quebras internas."""

    def format(self, record: logging.LogRecord) -> str:
        """Formata registro inserindo marcadores de inicio e fim de ciclo."""
        rendered = super().format(record)
        msg = record.getMessage()
        tag = msg.split(" ", 1)[0] if msg.startswith("[c") else ""
        if " OFERTA   |" in msg:
            return f"\n{f' INICIO {tag} '.center(74, '=')}\n{rendered}"
        if any(marker in msg for marker in _END_CYCLE_MARKERS):
            return f"{rendered}\n{f' FIM {tag} '.center(74, '=')}"
        if " STOP_WIN |" in msg or " STOP     |" in msg:
            return f"\n{rendered}"
        return rendered


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para operacao linear MT5/Paper com Laya System 1."""
    handler = logging.StreamHandler()
    handler.setFormatter(_SectionFormatter("%(asctime)s | %(levelname)-4s | %(message)s", datefmt="%H:%M:%S"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Executa motor linear Laya System 1 (Deriv MT5 ou Paper).")
    parser.add_argument("--settings", default="config/settings.json")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--symbols", default="EURUSD,USDCHF,EURGBP,CADCHF,CHFJPY,USDJPY,GBPUSD")
    parser.add_argument("--granularity", type=int, default=86400)
    parser.add_argument("--broker", choices=["paper", "mt5"], default="mt5")
    parser.add_argument("--risk-pct", type=float, default=0.05)
    parser.add_argument("--max-spread-bps", type=float, default=3.0)
    parser.add_argument("--max-drift-atr", type=float, default=0.50)
    parser.add_argument("--take-profit-bps", type=float, default=30.0)
    parser.add_argument("--stop-loss-bps", type=float, default=15.0)
    parser.add_argument("--tp-atr-mult", type=float, default=2.0)
    parser.add_argument("--sl-atr-mult", type=float, default=1.0)
    parser.add_argument("--min-zscore", type=float, default=2.0)
    parser.add_argument("--daily-target-pct", type=float, default=0.10)
    parser.add_argument("--base-profit-pct", type=float, default=0.02)
    parser.add_argument("--min-margin", type=float, default=0.005)
    parser.add_argument("--conflict-margin", type=float, default=0.0)
    parser.add_argument("--min-adx", type=float, default=12.0)
    parser.add_argument("--max-atr-ratio", type=float, default=2.5)
    parser.add_argument("--min-hurst", type=float, default=0.42)
    parser.add_argument("--exhaustion-adx", type=float, default=40.0)
    parser.add_argument("--no-consensus-gate", action="store_true")
    parser.add_argument("--enable-gates", action="store_true")
    parser.add_argument("--require-ema-trend", action="store_true")
    parser.add_argument(
        "--recovery-mode",
        choices=["recovery_capped", "loss_plus_win", "fixed", "anti_martingale"],
        default="anti_martingale",
    )
    parser.add_argument("--consensus-model", default="config/models/mt5_eurusd_h1_v1.json")
    parser.add_argument("--candles", type=int, default=250)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--monitor-interval-seconds", type=int, default=5)
    parser.add_argument("--max-hold-hours", type=float, default=360.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    gate_cfg = LinearGateConfig(
        enabled=args.enable_gates,
        max_spread_bps=args.max_spread_bps,
        max_entry_drift_atr=args.max_drift_atr,
        min_ensemble_margin=args.min_margin,
        require_consensus=not args.no_consensus_gate,
        conflict_margin=args.conflict_margin,
        min_adx=args.min_adx,
        max_atr_ratio=args.max_atr_ratio,
        min_hurst=args.min_hurst,
        exhaustion_adx=args.exhaustion_adx,
        require_ema_trend=args.require_ema_trend,
        min_zscore=args.min_zscore,
    )
    sym_list = _parse_symbols(args.symbols, args.symbol)
    coro = (
        run_linear_once(
            Path(args.settings),
            symbol=args.symbol,
            symbols=sym_list,
            granularity_seconds=args.granularity,
            broker_kind=args.broker,
            risk_pct=args.risk_pct,
            take_profit_bps=args.take_profit_bps,
            stop_loss_bps=args.stop_loss_bps,
            daily_target_pct=args.daily_target_pct,
            base_profit_pct=args.base_profit_pct,
            recovery_mode=args.recovery_mode,
            consensus_model_path=args.consensus_model,
            gate_config=gate_cfg,
            candle_window=args.candles,
            tp_atr_mult=args.tp_atr_mult,
            sl_atr_mult=args.sl_atr_mult,
        )
        if args.once
        else run_linear_loop(
            Path(args.settings),
            symbol=args.symbol,
            symbols=sym_list,
            granularity_seconds=args.granularity,
            broker_kind=args.broker,
            risk_pct=args.risk_pct,
            take_profit_bps=args.take_profit_bps,
            stop_loss_bps=args.stop_loss_bps,
            daily_target_pct=args.daily_target_pct,
            base_profit_pct=args.base_profit_pct,
            recovery_mode=args.recovery_mode,
            consensus_model_path=args.consensus_model,
            gate_config=gate_cfg,
            candle_window=args.candles,
            poll_seconds=args.poll_seconds,
            monitor_interval_seconds=args.monitor_interval_seconds,
            max_hold_hours=args.max_hold_hours,
            tp_atr_mult=args.tp_atr_mult,
            sl_atr_mult=args.sl_atr_mult,
        )
    )
    return asyncio.run(coro)


if __name__ == "__main__":
    raise SystemExit(main())
