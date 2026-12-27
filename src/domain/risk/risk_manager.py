"""Estado financeiro persistente para Kelly e recuperacao por payout."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime
from decimal import Decimal
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo


def _parse_finite_float(value: Any, *, non_negative: bool = False) -> float:
    """Valida numero finito sem aceitar booleanos."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("valor float invalido")
    parsed = float(value)
    if not isfinite(parsed) or (non_negative and parsed < 0.0):
        raise ValueError("valor float fora da faixa")
    return parsed


def _parse_non_neg_int(value: Any) -> int:
    """Valida inteiro nao negativo sem aceitar booleanos ou floats."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("valor inteiro invalido")
    return int(value)


def _parse_id_set(value: Any) -> set[int]:
    """Valida colecao de IDs inteiros sem aceitar booleanos ou duplicidade."""
    if not isinstance(value, (list, set, tuple)):
        raise ValueError("colecao de IDs invalida")
    result: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("ID invalido")
        result.add(int(item))
    if isinstance(value, (list, tuple)) and len(result) != len(value):
        raise ValueError("IDs duplicados")
    return result


class RiskManager:
    """Rastreia banca, perdas pendentes, limites diarios e liquidacoes idempotentes."""

    def __init__(self, config: dict[str, Any] | None = None, *, logger: Any = None) -> None:
        self.config = config or {}
        self.risk_params: dict[str, Any] = dict(self.config.get("params") or {"stake_min": 1.0})
        brakes_cfg = dict(self.config.get("brakes") or {})
        self.initial_bankroll: float = 0.0
        self.total_session_profit: float = 0.0
        self.peak_session_profit: float = 0.0
        self.active_contract_ids: list[int] = []
        self.contract_to_symbol: dict[int, str] = {}
        self.contract_stakes: dict[int, float] = {}
        self.contract_requested_stakes: dict[int, float] = {}
        self.cluster_results: dict[int, float] = {}
        self.expected_cluster_settlements: int = 0
        self.logger = logger
        self.session_trade_count = 0
        self.pending_loss = 0.0
        self.recovery_losses = 0
        self.consecutive_losses: int = 0
        self.last_loss_epoch: float | None = None
        self.daily_timezone: str = str(brakes_cfg.get("daily_timezone") or "America/Sao_Paulo")
        self.daily_date: str = ""
        self.daily_initial_bankroll: float = 0.0
        self.daily_realized_pnl: float = 0.0
        self.daily_opened_trade_count: int = 0
        self.daily_settled_trade_count: int = 0
        self.opened_contract_ids: set[int] = set()
        self.paroli_step: int = 0
        self.paroli_last_stake: float = 0.0
        self.paroli_last_profit: float = 0.0
        self.settled_contract_ids: set[int] = set()
        self.state_corrupted: bool = False

    def _current_daily_date(self, epoch: float) -> str:
        """Retorna a data local do dia operacional a partir de epoch UTC."""
        return datetime.fromtimestamp(float(epoch), tz=UTC).astimezone(ZoneInfo(self.daily_timezone)).date().isoformat()

    def ensure_daily_window(self, epoch: float | None = None, *, bankroll: float | None = None) -> None:
        """Inicializa ou reinicia os contadores diarios na virada da data local."""
        now_epoch = float(time.time() if epoch is None else epoch)
        target_date = self._current_daily_date(now_epoch)
        ref_bankroll = self.initial_bankroll + self.total_session_profit if bankroll is None else float(bankroll)
        if self.daily_date != target_date:
            self.daily_date = target_date
            self.daily_realized_pnl = 0.0
            self.daily_opened_trade_count = 0
            self.daily_settled_trade_count = 0
            self.opened_contract_ids.clear()
            self.daily_initial_bankroll = float(ref_bankroll)
        elif self.daily_initial_bankroll <= 0.0 and ref_bankroll > 0.0:
            self.daily_initial_bankroll = float(ref_bankroll)

    def set_initial_bankroll(self, amount: float) -> None:
        """Define a banca inicial para rastreamento da sessao."""
        self.initial_bankroll = float(amount)
        self.ensure_daily_window(bankroll=amount)

    def reset_session(self, bankroll: float) -> None:
        """Reinicia lucro acumulado da sessao mantendo referencia da banca."""
        self.initial_bankroll = float(bankroll)
        self.total_session_profit = 0.0
        self.peak_session_profit = 0.0
        self.session_trade_count = 0
        self.pending_loss = 0.0
        self.recovery_losses = 0
        self.paroli_step = 0
        self.paroli_last_stake = 0.0
        self.paroli_last_profit = 0.0
        self.ensure_daily_window(bankroll=bankroll)

    def register_open_contract(
        self,
        contract_id: int,
        symbol: str,
        stake: float,
        *,
        opened_at: float | None = None,
    ) -> None:
        """Registra contrato aberto, sua stake efetiva e a abertura diaria."""
        cid = int(contract_id)
        if cid not in self.active_contract_ids:
            self.active_contract_ids.append(cid)
        self.contract_to_symbol[cid] = str(symbol)
        self.contract_stakes[cid] = float(stake)
        self.ensure_daily_window(opened_at)
        if cid not in self.opened_contract_ids:
            self.opened_contract_ids.add(cid)
            self.daily_opened_trade_count += 1

    def on_trade_settled(
        self,
        contract_id: int,
        profit: float,
        *,
        symbol: str | None = None,
        settled_at: float | None = None,
    ) -> float:
        """Atualiza lucro de sessao, contadores diarios e limpa contrato liquidado."""
        cid = int(contract_id)
        pnl = float(profit)
        if cid in self.settled_contract_ids:
            return 0.0
        now_epoch = float(time.time() if settled_at is None else settled_at)
        self.ensure_daily_window(now_epoch)
        self.settled_contract_ids.add(cid)
        settled_stake = float(self.contract_stakes.get(cid, 0.0))
        self.session_trade_count += 1
        self.daily_settled_trade_count += 1
        self.pending_loss = max(0.0, float(Decimal(str(self.pending_loss)) - Decimal(str(pnl))))
        self.recovery_losses = self.recovery_losses + 1 if pnl < 0 else self.recovery_losses
        if self.pending_loss == 0:
            self.recovery_losses = 0
        if pnl > 0.0:
            self.consecutive_losses = 0
            self.last_loss_epoch = None
        elif pnl < 0.0:
            self.consecutive_losses += 1
            self.last_loss_epoch = now_epoch
        max_steps = max(1, int(self.config.get("paroli", {}).get("max_steps", 2) or 2))
        if pnl > 0.0 and settled_stake > 0.0 and self.paroli_step + 1 < max_steps:
            self.paroli_step += 1
            self.paroli_last_stake = settled_stake
            self.paroli_last_profit = pnl
        else:
            self.paroli_step = 0
            self.paroli_last_stake = 0.0
            self.paroli_last_profit = 0.0
        if cid in self.active_contract_ids:
            self.active_contract_ids.remove(cid)
        self.contract_to_symbol.pop(cid, None)
        self.contract_stakes.pop(cid, None)
        self.contract_requested_stakes.pop(cid, None)
        self.total_session_profit = float(Decimal(str(self.total_session_profit)) + Decimal(str(pnl)))
        self.daily_realized_pnl = float(Decimal(str(self.daily_realized_pnl)) + Decimal(str(pnl)))
        self.peak_session_profit = max(self.peak_session_profit, self.total_session_profit)
        if symbol and self.logger is not None:
            self.logger.info(
                "RISK_STATUS | %s pico=%.2f queda=%.2f pendente=%.2f",
                symbol,
                self.initial_bankroll + self.peak_session_profit,
                self.peak_session_profit - self.total_session_profit,
                self.pending_loss,
            )
            self.logger.debug(
                "RISK_SETTLED | %s cid=%s pnl=%+.2f total=%+.2f", symbol, cid, pnl, self.total_session_profit
            )
        return pnl

    def get_state(self) -> dict[str, Any]:
        """Serializa estado financeiro minimo para persistencia de sessao."""
        return {
            "session_trade_count": self.session_trade_count,
            "initial_bankroll": self.initial_bankroll,
            "total_session_profit": self.total_session_profit,
            "peak_session_profit": self.peak_session_profit,
            "pending_loss": self.pending_loss,
            "recovery_losses": self.recovery_losses,
            "consecutive_losses": self.consecutive_losses,
            "last_loss_epoch": self.last_loss_epoch,
            "daily_timezone": self.daily_timezone,
            "daily_date": self.daily_date,
            "daily_initial_bankroll": self.daily_initial_bankroll,
            "daily_realized_pnl": self.daily_realized_pnl,
            "daily_opened_trade_count": self.daily_opened_trade_count,
            "daily_settled_trade_count": self.daily_settled_trade_count,
            "opened_contract_ids": sorted(self.opened_contract_ids),
            "paroli_step": self.paroli_step,
            "paroli_last_stake": self.paroli_last_stake,
            "paroli_last_profit": self.paroli_last_profit,
            "settled_contract_ids": sorted(self.settled_contract_ids),
        }

    def restore_state(self, payload: dict[str, Any] | None) -> None:
        """Restaura estado financeiro minimo de sessao anterior com validacao estrita."""
        if payload is None:
            return
        if not isinstance(payload, dict):
            self.state_corrupted = True
            if self.logger is not None:
                self.logger.warning("RISK_RESTORE_CORRUPTED | motivo=payload_nao_dict")
            return
        try:
            initial_bankroll = _parse_finite_float(
                payload.get("initial_bankroll", self.initial_bankroll), non_negative=True
            )
            total_profit = _parse_finite_float(payload.get("total_session_profit", 0.0))
            peak_profit = _parse_finite_float(payload.get("peak_session_profit", total_profit))
            pending_loss = _parse_finite_float(payload.get("pending_loss", 0.0), non_negative=True)
            recovery_losses = _parse_non_neg_int(payload.get("recovery_losses", 0))
            consecutive_losses = _parse_non_neg_int(payload.get("consecutive_losses", 0))
            raw_last_loss = payload.get("last_loss_epoch")
            last_loss_epoch = None if raw_last_loss is None else _parse_finite_float(raw_last_loss, non_negative=True)
            raw_tz = payload.get("daily_timezone", self.daily_timezone)
            if not isinstance(raw_tz, str) or not raw_tz.strip():
                raise ValueError("daily_timezone invalido")
            ZoneInfo(raw_tz)
            raw_date = payload.get("daily_date", "")
            if not isinstance(raw_date, str):
                raise ValueError("daily_date invalido")
            if raw_date:
                date.fromisoformat(raw_date)
            daily_initial = _parse_finite_float(payload.get("daily_initial_bankroll", 0.0), non_negative=True)
            daily_pnl = _parse_finite_float(payload.get("daily_realized_pnl", 0.0))
            daily_opened = _parse_non_neg_int(payload.get("daily_opened_trade_count", 0))
            daily_settled = _parse_non_neg_int(payload.get("daily_settled_trade_count", 0))
            opened_ids = _parse_id_set(payload.get("opened_contract_ids", []))
            paroli_step = _parse_non_neg_int(payload.get("paroli_step", 0))
            paroli_last_stake = _parse_finite_float(payload.get("paroli_last_stake", 0.0), non_negative=True)
            paroli_last_profit = _parse_finite_float(payload.get("paroli_last_profit", 0.0), non_negative=True)
            settled_ids = _parse_id_set(payload.get("settled_contract_ids", []))
            session_trades = _parse_non_neg_int(payload.get("session_trade_count", len(settled_ids)))
            if (consecutive_losses > 0) != (last_loss_epoch is not None):
                raise ValueError("last_loss_epoch incoerente com consecutive_losses")
            if (
                initial_bankroll > 0.0
                and (daily_opened > 0 or daily_settled > 0 or daily_pnl != 0.0)
                and daily_initial <= 0.0
            ):
                raise ValueError("daily_initial_bankroll obrigatoria")
        except Exception as exc:
            self.state_corrupted = True
            if self.logger is not None:
                self.logger.warning("RISK_RESTORE_CORRUPTED | motivo=%s", exc)
            return
        self.initial_bankroll = initial_bankroll
        self.total_session_profit = total_profit
        self.peak_session_profit = max(0.0, total_profit, peak_profit)
        self.pending_loss = pending_loss
        self.recovery_losses = recovery_losses
        self.consecutive_losses = consecutive_losses
        self.last_loss_epoch = last_loss_epoch
        self.daily_timezone = raw_tz
        self.daily_date = raw_date
        self.daily_initial_bankroll = daily_initial
        self.daily_realized_pnl = daily_pnl
        self.daily_opened_trade_count = daily_opened
        self.daily_settled_trade_count = daily_settled
        self.opened_contract_ids = opened_ids
        self.paroli_step = paroli_step
        self.paroli_last_stake = paroli_last_stake
        self.paroli_last_profit = paroli_last_profit
        self.settled_contract_ids = settled_ids
        self.session_trade_count = session_trades
        self.state_corrupted = False
