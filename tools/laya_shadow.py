"""Observa Laya R_10 M5, cotações demo e resultados hipotéticos por ticks."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from tools.laya_paired_inference import load_agent, score_batch
from tools.laya_paired_sources import CHECKPOINT, V4, frozen_sources


PERIOD = 300
VARIANTS = ("v4", "curta")
QUOTE_FIELDS = frozenset(
    {"proposal", "amount", "basis", "contract_type", "currency", "underlying_symbol", "duration", "duration_unit"}
)


def prices(values: dict) -> dict | None:
    """Valida preços, timestamp de referência e payout de uma proposta."""
    try:
        ask, gross, spot = (float(values[key]) for key in ("ask_price", "payout", "spot"))
        epoch = int(values["spot_time"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, (ask, gross, spot))) or not (0 < ask < gross and spot > 0 and epoch > 0):
        return None
    return {"ask": ask, "payout": gross, "spot": spot, "spot_epoch": epoch, "break_even": ask / gross}


def resolve_ticks(history: dict, start: int) -> dict | None:
    """Usa o primeiro tick após a referência de entrada e o último até o vencimento proxy."""
    end = start + PERIOD
    ticks = sorted((int(t), float(p)) for t, p in zip(history.get("times", []), history.get("prices", []), strict=True))
    valid = [(t, p) for t, p in ticks if start < t <= end and math.isfinite(p) and p > 0]
    if len(valid) < 2 or valid[0][0] - start > 4 or end - valid[-1][0] > 4:
        return None
    (entry_epoch, entry), (exit_epoch, exit_spot) = valid[0], valid[-1]
    return {"entry": entry, "entry_epoch": entry_epoch, "exit": exit_spot, "exit_epoch": exit_epoch}


def scenario(snapshot, direction: str) -> bool:
    """Identifica a primeira vela contra a tendência forte, com sinais simétricos."""
    sign = 1 if direction == "CALL" else -1
    return (
        snapshot.streak == sign
        and snapshot.ema_spread_atr * sign <= -0.50
        and snapshot.adx_14 >= 25
        and snapshot.di_diff_14 * sign < 0
    )


async def request_quote(ws, request: dict, epoch: int, deadline: float) -> dict:
    """Solicita somente proposal e classifica a cobertura sem registrar credenciais."""
    if request.get("proposal") != 1 or not request.keys() <= QUOTE_FIELDS:
        raise ValueError("O observador aceita exclusivamente propostas")
    sent = time.time()
    if sent >= deadline:
        return {"status": "atraso"}
    try:
        reply = await ws.send(request, timeout=max(1, math.ceil(deadline - sent)))
    except (TimeoutError, RuntimeError, OSError):
        return {"status": "sem_resposta", "request_epoch": sent}
    received = time.time()
    payload = reply.get("proposal")
    quote = prices(payload) if isinstance(payload, dict) else None
    if quote is None:
        return {"status": "proposta_invalida", "request_epoch": sent, "response_epoch": received}
    status = "ok" if epoch <= quote["spot_epoch"] <= deadline and received <= deadline else "fora_da_janela"
    return {
        **quote,
        "status": status,
        "request_epoch": sent,
        "response_epoch": received,
        "proxy_start_epoch": math.floor(received),
    }


def append(stream, event: dict) -> None:
    """Persiste cada evento para preservar as decisões já registradas."""
    stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


async def settle(market, boundary: int, quotes: dict, stream) -> None:
    """Anexa resultado hipotético por lado, incluindo cobertura de ticks."""
    for side, quote in quotes.items():
        if quote["status"] != "ok":
            continue
        start = quote["proxy_start_epoch"]
        await asyncio.sleep(max(0, start + PERIOD + 3 - time.time()))
        try:
            response = await market.send(
                {"ticks_history": "R_10", "style": "ticks", "start": start, "end": start + PERIOD, "count": 200},
                timeout=10,
            )
            result = resolve_ticks(response.get("history", {}), start)
        except (TimeoutError, RuntimeError, OSError, ValueError, TypeError):
            result = None
        event = {
            "event": "outcome",
            "epoch": boundary,
            "direction": side,
            "status": "sem_ticks",
            "proxy_start_epoch": start,
            "proxy_expiry_epoch": start + PERIOD,
        }
        if result is not None:
            signed = (result["exit"] - result["entry"]) * (1 if side == "CALL" else -1)
            event.update(result, status="proxy_ticks", win=signed > 0)
        append(stream, event)


def without_keltner(settings: dict) -> dict:
    """Copia a politica inteira, desligando apenas o limite de Keltner."""
    laya = settings["laya"]
    policy = {**laya["skip_policy"], "max_keltner_pct_b": 0.0}
    return {**settings, "laya": {**laya, "skip_policy": policy}}


async def collect(args, sources, model, stream) -> None:
    """Executa ciclos alinhados com modelo congelado e autenticação exclusiva em demo."""
    from src.application.services.auth_manager import AuthManager  # noqa: PLC0415
    from src.application.services.orchestrator.ws_bootstrap import resolve_public_ws_url  # noqa: PLC0415
    from src.domain.indicators.technical_indicators import compute_indicators  # noqa: PLC0415
    from src.domain.models.market_data import Candle  # noqa: PLC0415
    from src.domain.models.trade import TradeDirection  # noqa: PLC0415
    from src.domain.services.laya_skip_policy import evaluate_laya_skip  # noqa: PLC0415
    from src.infrastructure.api.websocket_manager import WebSocketManager  # noqa: PLC0415
    from src.infrastructure.handlers.trade_handler_requests import build_proposal_request  # noqa: PLC0415
    from src.infrastructure.inference import laya_decision_adapter  # noqa: PLC0415

    config = json.loads(Path("config/settings.json").read_bytes())
    settings = config if sources is None else sources.settings
    ablated = without_keltner(settings) if sources is None else None
    if sources is None:
        adapter = laya_decision_adapter.LayaDecisionAdapter(
            model_id=settings["laya"]["model_id"],
            device=args.device,
            context_candles=settings["laya"]["context_candles"],
        )
        adapter._agent = model
        variants = ("atual",)
        questions = {"atual": laya_decision_adapter._LAYA_QUESTIONS}
        model.system_one("{}", questions["atual"], max_len=256)
        reference = laya_decision_adapter.LAYA_RUBRIC_VERSION
    else:
        variants, questions, reference = VARIANTS, sources.questions, V4
    load_dotenv(Path(".env"))
    auth = AuthManager("demo", config)
    session = await auth.open_trading_session()
    market = WebSocketManager(resolve_public_ws_url(config))
    broker = WebSocketManager(session.ws_url)
    try:
        await market.connect(open_timeout=15)
        await broker.connect(open_timeout=15)
        next_epoch = (int(time.time()) // PERIOD + 1) * PERIOD
        append(
            stream,
            {
                "event": "manifest",
                "mode": "demo_shadow",
                "proxy_clock": "post_inference_quote_response",
                "stake": args.stake,
                "checkpoint": CHECKPOINT,
                "source_commit": V4 if sources is not None else None,
                "experiment": "keltner_isolado" if sources is None else "rubricas",
                "rubric": reference,
                "variants": variants,
                "questions": {k: questions[k] for k in variants},
                "policy": settings["laya"]["skip_policy"],
                "min_payout": settings["risk_management"]["params"]["min_payout_rate"],
                "slippage_atr": settings["orchestrator"]["execution"]["max_adverse_spot_slippage_atr"],
            },
        )
        print("Observador demo conectado. Aguardando próxima fronteira M5.", flush=True)
        async with asyncio.TaskGroup() as tasks:
            for boundary in range(next_epoch, next_epoch + args.cycles * PERIOD, PERIOD):
                deadline = boundary + settings["laya"]["skip_policy"]["max_entry_delay_seconds"]
                await asyncio.sleep(max(0, boundary + 0.5 - time.time()))
                try:
                    payload = await market.send(
                        {
                            "ticks_history": "R_10",
                            "style": "candles",
                            "granularity": PERIOD,
                            "end": boundary - 1,
                            "count": 250,
                        },
                        timeout=5,
                    )
                    candles = sorted(payload.get("candles", []), key=lambda b: int(b["epoch"]))
                    if [int(b["epoch"]) for b in candles] != list(range(boundary - 250 * PERIOD, boundary, PERIOD)):
                        raise ValueError("Histórico M5 incompleto")
                    bars = [
                        Candle(
                            "R_10",
                            *(float(b[k]) for k in ("open", "high", "low", "close")),
                            datetime.fromtimestamp(int(b["epoch"]), UTC),
                            int(b["epoch"]),
                        )
                        for b in candles
                    ]
                    snapshot = compute_indicators(bars, settings)
                    if ablated is None:
                        rows = await asyncio.to_thread(score_batch, model, sources, [bars], variants)
                    else:
                        decision = await adapter.decide("R_10", bars, snapshot.to_dict(), settings)
                        baseline = evaluate_laya_skip(decision, snapshot, settings)
                        candidate = evaluate_laya_skip(decision, snapshot, ablated)
                        rows = [
                            {
                                "variant": "atual",
                                "direction": decision.direction.name,
                                "probability": decision.probability,
                                "skip_full": baseline.should_skip,
                                "reason_full": baseline.reason,
                                "skip_sem_keltner": candidate.should_skip,
                                "reason_sem_keltner": candidate.reason,
                            }
                        ]
                except (TimeoutError, RuntimeError, OSError, ValueError, KeyError, TypeError):
                    append(stream, {"event": "cycle", "epoch": boundary, "status": "sem_decisao"})
                    continue
                inference_epoch = time.time()
                directions = sorted({row["direction"] for row in rows})
                requests = (
                    build_proposal_request(
                        "R_10", TradeDirection[side], args.stake, {"duration": 5, "duration_unit": "m"}
                    )
                    for side in directions
                )
                replies = await asyncio.gather(
                    *(request_quote(broker, request, boundary, deadline) for request in requests)
                )
                quotes = dict(zip(directions, replies, strict=True))
                for row in rows:
                    row["primeira_vela_contra_tendencia_forte"] = scenario(snapshot, row["direction"])
                    row["decisao_na_janela"] = inference_epoch <= deadline
                append(
                    stream,
                    {
                        "event": "cycle",
                        "epoch": boundary,
                        "status": "ok",
                        "signals": rows,
                        "quotes": quotes,
                        "inference_epoch": inference_epoch,
                        "features": {
                            "close": snapshot.close,
                            "atr": snapshot.atr_14,
                            "streak": snapshot.streak,
                            "spread_atr": snapshot.ema_spread_atr,
                            "adx_fast": snapshot.adx_14,
                            "di_diff_fast": snapshot.di_diff_14,
                        },
                    },
                )
                tasks.create_task(settle(market, boundary, quotes, stream))
    finally:
        await asyncio.gather(market.close(), broker.close())


def main() -> None:
    """Executa uma coleta finita com arquivo JSONL exclusivo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--stake", type=float, default=10.0)
    parser.add_argument("--keltner", action="store_true", help="Compara a rubrica operacional com e sem o veto Keltner")
    args = parser.parse_args()
    if args.cycles < 1 or not math.isfinite(args.stake) or args.stake < 1:
        parser.error("Use ao menos um ciclo e stake cotada a partir de US$ 1")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    if args.device == "cpu":
        import torch  # noqa: PLC0415

        torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.keltner:
        with args.output.open("x", encoding="utf-8") as stream:
            asyncio.run(collect(args, None, load_agent(args.device), stream))
        return
    with args.output.open("x", encoding="utf-8") as stream, frozen_sources() as sources:
        model = load_agent(args.device)
        # Aquece o backend antes de abrir as conexões e de começar a janela.
        model.system_one("{}", sources.questions["curta"], max_len=256)
        asyncio.run(collect(args, sources, model, stream))


if __name__ == "__main__":
    main()
