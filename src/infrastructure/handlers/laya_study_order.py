"""Guardas do adaptador para as ordens do estudo Laya."""

import asyncio
import time
from math import floor, isfinite

from src.domain.models.laya_execution import (
    LayaEntryWindow,
    laya_contract_duration_seconds,
    laya_cycle_granularity,
    laya_entry_window_seconds,
    laya_execution_mode,
)
from src.domain.models.trade import TradeDirection
from src.domain.risk.laya_edge import has_positive_edge
from src.domain.risk.laya_stake import demo_stake_sizing
from src.infrastructure.api.deriv_protocol import parse_balance
from src.infrastructure.handlers.trade_handler_errors import (
    AdverseTickError,
    FinalStakeVetoError,
    PayoutBreakevenVetoError,
    SignalExpiredError,
)
from src.infrastructure.handlers.trade_handler_proposal_quote import (
    contract_profit_rate,
    validate_adverse_spot_slippage,
)
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence


def laya_order_window(params: dict) -> LayaEntryWindow:
    """Exige a identidade temporal associada à ordem do estudo."""
    window = params.get("_laya_window")
    if not isinstance(window, LayaEntryWindow) or window.candle_epoch <= 0:
        raise SignalExpiredError("Ordem Laya sem identidade temporal")
    return window


def laya_order_remaining(params: dict) -> float:
    """Impede operações pré-envio a partir do fim da janela."""
    seconds = laya_order_window(params).remaining(time.time())
    clock = asyncio.get_running_loop().time()
    deadline = params.setdefault("_laya_deadline", clock + seconds)
    seconds = min(seconds, deadline - clock)
    if seconds <= 0:
        raise SignalExpiredError("Prazo de despacho da ordem Laya expirado")
    return seconds


async def resolve_fresh_laya_quote(handler, symbol, direction, stake, params, request, timeout, resolve):
    """Recota ticks antigos ou ligeiramente adiantados dentro do prazo do sinal."""
    window = laya_order_window(params)
    try:
        async with asyncio.timeout(laya_order_remaining(params)):
            while True:
                laya_order_remaining(params)
                quote = await resolve(handler, symbol, direction, stake, {}, request, timeout)
                laya_order_remaining(params)
                spot_time = guard_spot_time(quote[3])
                now = time.time()
                if window.closed_at <= spot_time <= now:
                    return quote
                if not 0 < spot_time <= now + 2 or spot_time >= window.closed_at + window.seconds:
                    raise SignalExpiredError(
                        f"Horário do spot Laya incompatível com a janela | spot={spot_time:.2f} | "
                        f"agora={now:.2f} | fronteira={window.closed_at}"
                    )
                await asyncio.sleep(min(0.25, laya_order_remaining(params)))
    except TimeoutError as exc:
        raise SignalExpiredError("Prazo encerrado sem spot Laya atualizado") from exc


def guard_laya_study_order(handler, symbol: str, stake: float, params: dict) -> LayaStudyEvidence | None:
    """Bloqueia compras Laya sem a autorização demo da sessão autenticada."""
    if not any(key in params for key in ("_laya_study", "_laya_sizing", "_laya_spot_guard")):
        return None
    mode = laya_execution_mode(handler.config)
    evidence = params.get("_laya_study")
    expected_dur = laya_contract_duration_seconds(handler.config) // 60
    stake_min = float(params.get("stake_min", 1.0) or 1.0)
    raw_syms = list((handler.config or {}).get("symbols") or [])
    anchor = (handler.config or {}).get("anchor")
    if anchor:
        raw_syms.append(anchor)
    allowed_symbols = (
        ({str(s).strip() for s in raw_syms if str(s).strip()} or {"R_10"})
        if isinstance(evidence, LayaStudyEvidence) and evidence.study_id == "demo-live"
        else {"R_10"}
    )
    if (
        mode == "shadow"
        or not isinstance(evidence, LayaStudyEvidence)
        or evidence.mode != mode
        or not evidence.account_id
        or evidence.account_id != handler.laya_demo_account_id
        or evidence.account_id != handler.deriv_account_id
        or handler.trading_transport != "ws"
        or symbol not in allowed_symbols
        or stake < stake_min
        or not isfinite(stake)
        or (evidence.study_id != "demo-live" and stake != 1.0)
        or params.get("duration") != expected_dur
        or params.get("duration_unit") != "m"
        or params.get("_purchase_intent") is None
        or not callable(getattr(handler.market_writer, "persist_contract_audit", None))
        or (mode == "kelly" and (evidence.prob_lower is None or not evidence.calibration_id))
    ):
        raise RuntimeError("Compra Laya bloqueada fora do perfil de estudo demo")
    window = laya_order_window(params)
    if (
        window.seconds != laya_entry_window_seconds(handler.config)
        or window.granularity != laya_cycle_granularity(handler.config)
        or window.candle_epoch % window.granularity
    ):
        raise SignalExpiredError("Janela Laya incompatível com o SSOT")
    laya_order_remaining(params)
    return evidence


async def check_laya_study_quote(handler, symbol, direction, params, request, timeout, resolve):
    """Revalida cotação e retorna o alvo em centavos com o saldo atualizado."""
    window = laya_order_window(params)
    evidence = params["_laya_study"]
    formal_study = evidence.study_id != "demo-live"
    stake = float(request.get("amount", 1.0) or 1.0)
    with_window = laya_order_remaining(params)
    try:
        async with asyncio.timeout(with_window):
            balance = parse_balance(await handler.ws.send({"balance": 1}, timeout=timeout))
    except TimeoutError as exc:
        raise SignalExpiredError("Prazo encerrado aguardando saldo final") from exc
    quote = await resolve_fresh_laya_quote(handler, symbol, direction, stake, params, request, timeout, resolve)
    laya_order_remaining(params)
    proposal_id, ask, payout, proposal = quote
    rate = contract_profit_rate(payout, ask) if payout is not None else None
    if not proposal_id.strip() or abs(ask - stake) >= 0.005 or rate is None or (formal_study and ask != 1.0):
        raise RuntimeError("Cotação Laya inválida para a stake calculada")
    risk = handler.config.get("risk_management", {})
    score_key = "laya_score_call" if direction is TradeDirection.CALL else "laya_score_put"
    eff_prob = evidence.prob_lower if evidence.prob_lower is not None else float(params.get(score_key, 0.5))
    if window.granularity == 60 and not formal_study and not has_positive_edge(eff_prob, rate):
        raise PayoutBreakevenVetoError(f"score={eff_prob:.2%} | mínimo>{1 / (1 + rate):.2%}")
    guard = params["_laya_spot_guard"]
    if float(guard.get("max_slip_atr", 0.0) or 0.0) > 0.0:
        guard["spot_time"] = guard_spot_time(proposal)
        validate_adverse_spot_slippage(direction, proposal, params)
    sizing = demo_stake_sizing(
        balance,
        rate,
        risk,
        evidence.mode,
        eff_prob,
        float(params["stake_min"]),
        pending_loss=float(params.get("_laya_pending_loss", 0.0) or 0.0),
        initial=bool(params.get("_laya_initial", False)),
        formal_study=formal_study,
    )
    max_cap = balance * min(float(risk.get("params", {}).get("max_stake_pct", 0.05) or 0.05), 0.05)
    target = floor(min(max_cap, sizing.stake) * 100 + 1e-9) / 100
    return quote, target, sizing.edge


async def resolve_laya_study_quote(handler, symbol, direction, params, request, timeout, resolve):
    """Recota uma vez com stake menor e revalida tudo antes de reservar intenção."""
    window = laya_order_window(params)
    evidence = params["_laya_study"]
    previous = 0.0
    args = (handler, symbol, direction, params, request, timeout, resolve)
    fixed_min = (
        str(((handler.config.get("risk_management") or {}).get("sizing") or {}).get("mode") or "").strip().lower()
        == "fixed_min"
    )
    try:
        quote, target, edge = await check_laya_study_quote(*args)
    except AdverseTickError:
        execution = handler.config.get("orchestrator", {}).get("execution", {})
        if fixed_min or not (
            window.granularity == 60
            and evidence.study_id == "demo-live"
            and execution.get("retry_slippage_once") is True
        ):
            raise
        previous = params["_laya_spot_guard"]["spot_time"]
        wait = max(0.0, previous + 2.1 - time.time())
        if wait >= laya_order_remaining(params):
            raise
        handler.logger.info("LAYA_RECOTE | %s | derrapagem | aguardo=%.2fs", symbol, wait)
        await asyncio.sleep(wait)
        laya_order_remaining(params)
        guard_laya_study_order(handler, symbol, float(request["amount"]), params)
        quote, target, edge = await check_laya_study_quote(*args)

    if fixed_min and quote[1] > float(params["stake_min"]) + 1e-6:
        raise RuntimeError("Cotação exige stake acima de stake_min em modo fixed_min")
    if (
        not fixed_min
        and window.granularity == 60
        and evidence.study_id == "demo-live"
        and float(params["stake_min"]) <= target < quote[1]
    ):
        handler.logger.info("LAYA_RECOTE | %s | cotada=$%.2f | alvo=$%.2f", symbol, quote[1], target)
        quote, target, edge = await check_laya_study_quote(
            handler, symbol, direction, params, dict(request, amount=target), timeout, resolve
        )
    if guard_spot_time(quote[3]) <= previous:
        raise SignalExpiredError("Recotação sem novo tick")
    proposal_id, ask, payout, _ = quote
    if not 0 < ask <= target:
        raise FinalStakeVetoError(
            f"Cotação final vetada pelo dimensionamento ou pelo edge | cotada={ask:.2f} | alvo={target:.2f}"
        )
    guard = params["_laya_spot_guard"]
    params["_laya_quote_audit"] = {
        "proposal_id": proposal_id,
        "quote_price": ask,
        "quote_payout": payout,
        "quote_ev": (edge if evidence.prob_lower is not None else None),
        "laya_signal_epoch": window.candle_epoch,
        "laya_signal_period_seconds": window.granularity,
        "laya_contract_duration_seconds": laya_contract_duration_seconds(handler.config),
        "laya_signal_signature": guard["signal_signature"],
        "model_version": evidence.model_version,
        "laya_study_id": evidence.study_id,
        "laya_execution_mode": evidence.mode,
        "laya_score_call": params["laya_score_call"],
        "laya_score_put": params["laya_score_put"],
        "laya_p_win_selected": evidence.prob_win,
        "laya_p_win_lower": evidence.prob_lower,
        "laya_calibration_id": evidence.calibration_id,
    }
    return quote


def guard_spot_time(proposal: dict) -> float:
    """Normaliza o timestamp presente na cotação do broker."""
    try:
        return float(proposal["spot_time"])
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Cotação Laya sem horário de spot válido") from exc
