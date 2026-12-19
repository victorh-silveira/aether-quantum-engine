"""Validação da conta de pesquisa após autenticação e reconexão na Deriv."""

import asyncio
from typing import Any

from src.domain.models.laya_execution import laya_execution_mode
from src.infrastructure.api.deriv_rest_client import DerivTradingSession


def update_study_account(orch: Any, session: DerivTradingSession | None = None) -> None:
    """Registra apenas contas demo USD ativas selecionadas e autenticadas pelo adaptador."""
    handler = getattr(orch, "trade_handler", None)
    if handler is None:
        return
    handler.laya_demo_account_id = ""
    if session is not None and _is_study_account(orch, session):
        handler.laya_demo_account_id = str(session.account_id)


def _is_study_account(orch: Any, session: DerivTradingSession) -> bool:
    """Confere os metadados provenientes da seleção autenticada de conta."""
    valid = (getattr(session, "account_type", ""), getattr(session, "currency", "")) == ("demo", "USD")
    if laya_execution_mode(getattr(orch, "config", {})) != "shadow" and not valid:
        raise ConnectionError("AUTH: estudo Laya exige conta demo ativa em USD")
    return valid


async def reset_empty_demo_balance(orch: Any, session: DerivTradingSession) -> DerivTradingSession:
    """Mantém o reset legado de saldo exclusivamente fora do estudo prospectivo."""
    if laya_execution_mode(getattr(orch, "config", {})) != "shadow":
        return session
    if getattr(orch, "_is_initial_boot", True) and orch.auth.mode == "demo" and session.balance <= 0.0:
        orch.logger.warning("AUTH: Saldo da conta demo e 0.0. Tentando resetar saldo...")
        try:
            client = orch.auth.rest_client()
            path = f"/trading/v1/options/accounts/{session.account_id}/reset-demo-balance"
            res = await asyncio.to_thread(client._request, "POST", path)
            new_bal = float(res.get("data", {}).get("balance", 0.0))
            if new_bal > 0.0:
                orch.logger.info("AUTH: Saldo demo resetado com sucesso para $%.2f", new_bal)
                session = await orch.auth.open_trading_session()
        except Exception as reset_err:
            orch.logger.error("AUTH: Falha ao resetar saldo demo: %s", reset_err)
    return session
