"""Revalida saldo, Kelly e amortizacao na proposta efetivamente comprada."""

import logging
import math

from src.domain.risk.kelly_recovery import sizing_from_config
from src.infrastructure.api.deriv_protocol import DerivProtocolError, DerivRejectedError, parse_balance
from src.infrastructure.handlers.trade_handler_proposal_quote import contract_profit_rate
from src.infrastructure.handlers.trade_handler_requests import require_current_signal_candle


async def resize_laya_proposal(handler, symbol, direction, stake, params, request, timeout, resolve):
    """Recota e permite uma ultima proposta conservadora no Kelly seletivo."""
    context = params["_laya_sizing"]
    config = context["config"]
    kelly = config.get("kelly", {})
    conservative_retry = (
        kelly.get("mode") == "kelly_selective"
        and not kelly.get("floor_enabled", False)
        and not config.get("recovery", {}).get("enabled", True)
    )
    for attempt in range(3 + int(conservative_retry)):
        fallback = attempt == 3
        if fallback:
            require_current_signal_candle(params)
        response = await handler.ws.send({"balance": 1}, timeout=timeout)
        try:
            balance = parse_balance(response)
        except (DerivProtocolError, DerivRejectedError) as exc:
            raise RuntimeError("LAYA_SIZING saldo atual invalido") from exc
        if balance <= 0:
            raise RuntimeError("LAYA_SIZING saldo atual invalido")
        if callable(on_balance := context.get("on_balance")):
            on_balance(balance)
        if fallback:
            require_current_signal_candle(params)
        proposal = await resolve(handler, symbol, direction, stake, {}, request, timeout)
        if fallback:
            require_current_signal_candle(params)
        prop_id, ask, payout, _ = proposal
        rate = contract_profit_rate(payout, ask) if payout is not None else None
        if not prop_id or rate is None:
            raise RuntimeError("LAYA_SIZING proposta sem payout ou ID valido")
        min_rate = float(config.get("params", {}).get("min_payout_rate", 0.0) or 0.0)
        if min_rate > 0.0 and rate < min_rate:
            raise RuntimeError(f"LAYA_SIZING payout abaixo do minimo: {rate:.2f} < {min_rate:.2f}")
        sizing = sizing_from_config(
            balance,
            float(context["probability"]),
            rate,
            float(context["pending"]),
            config,
            initial=context.get("initial", False),
            paroli_step=int(context.get("paroli_step", 0) or 0),
            paroli_last_stake=float(context.get("paroli_last_stake", 0.0) or 0.0),
            paroli_last_profit=float(context.get("paroli_last_profit", 0.0) or 0.0),
        )
        if sizing.stake <= 0.0:
            reason = "sem edge positivo" if sizing.edge <= 0.0 else "stake Kelly inviavel"
            raise RuntimeError(
                f"LAYA_SIZING {reason} | edge={100.0 * sizing.edge:.2f}% | "
                f"payout={100.0 * rate:.2f}% | equilibrio={100.0 / (1.0 + rate):.2f}%"
            )
        max_pct = float(config.get("params", {}).get("max_stake_pct", 0.05) or 0.05)
        cap = math.floor(balance * max_pct * 100 + 1e-9) / 100
        tol = max(0.05, stake * 0.01)
        fits_sizing = ask <= sizing.stake if fallback else abs(stake - sizing.stake) <= tol
        if sizing.fixed_initial:
            fits_sizing = ask == sizing.stake
        if abs(ask - stake) < 0.005 and sizing.minimum_stake <= ask <= cap + 1e-9 and fits_sizing:
            logger = logging.getLogger("AETH")
            if fallback:
                logger.info("KELLY_RECOTACAO | tentativa=%d | stake=$%.2f | alvo=$%.2f", attempt + 1, ask, sizing.stake)
            logger.info(
                "KELLY | source=%s | base=$%.2f | stake=$%.2f | f=%.2f | payout=%.2f | edge=%.2f | banca=$%.2f",
                sizing.source,
                sizing.base_stake,
                ask,
                sizing.kelly_raw,
                rate,
                sizing.edge,
                balance,
            )
            logger.info(
                "RECOVERY | pending=$%.2f | parcela=$%.2f | etapas=%d | cap=%s",
                sizing.pending_loss,
                sizing.recovery_slice,
                sizing.recovery_steps,
                sizing.capped,
            )
            return proposal
        stake = max(sizing.minimum_stake, min(stake, sizing.stake)) if attempt == 2 else sizing.stake
        request = dict(request, amount=stake)
    raise RuntimeError("LAYA_SIZING cotacao instavel; nenhuma compra enviada")
