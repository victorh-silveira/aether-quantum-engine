"""Servico de aplicacao para execucao linear via Laya System 1 + indicadores completos."""

from __future__ import annotations

import logging
from typing import Any

from src.application.ports.linear_broker import LayaLinearDecisionPort, LinearBrokerPort
from src.domain.decision.linear_gates import LinearGateConfig, compute_zscore_20, evaluate_linear_gates
from src.domain.decision.linear_logl2_policy import LinearLogL2Model
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.linear_order import (
    LinearOrderRequest,
    LinearPosition,
    LinearSide,
    LinearTradeOutcome,
    build_linear_cycle_settings,
    compute_linear_ensemble_side,
    compute_linear_stake_sizing,
    compute_linear_tp_sl_prices,
    log_linear_snapshot,
)
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection


class LinearExecutionService:
    """Coordena indicadores completos, Laya System 1 e execucao linear sem stop loss."""

    def __init__(
        self,
        broker: LinearBrokerPort,
        decider: LayaLinearDecisionPort,
        *,
        symbol: str = "1HZ25V",
        settings: dict[str, Any] | None = None,
        granularity_seconds: int = 3600,
        risk_pct: float = 0.05,
        take_profit_bps: float = 40.0,
        stop_loss_bps: float = 0.0,
        daily_target_pct: float = 0.02,
        base_profit_pct: float = 0.02,
        recovery_mode: str = "recovery_capped",
        consensus_model: LinearLogL2Model | None = None,
        gate_config: LinearGateConfig | None = None,
        tp_atr_mult: float = 0.0,
        sl_atr_mult: float = 0.0,
    ) -> None:
        """Inicializa o servico validando o teto global de 5%, meta diaria e recovery."""
        if not 0.0 < risk_pct <= 0.05:
            raise ValueError("risk_pct deve respeitar o teto global de 5%")
        if (
            take_profit_bps <= 0.0
            or stop_loss_bps < 0.0
            or tp_atr_mult < 0.0
            or sl_atr_mult < 0.0
            or daily_target_pct <= 0.0
            or not 0.0 < base_profit_pct <= daily_target_pct
        ):
            raise ValueError("Parametros lineares invalidos")
        if recovery_mode not in ("recovery_capped", "loss_plus_win", "fixed", "anti_martingale"):
            raise ValueError(f"Modo de recovery invalido: {recovery_mode}")
        self.broker = broker
        self.decider = decider
        self.symbol = symbol
        self.settings = dict(settings or {})
        self.granularity_seconds = int(granularity_seconds)
        self.risk_pct = risk_pct
        self.take_profit_bps = take_profit_bps
        self.stop_loss_bps = stop_loss_bps
        self.tp_atr_mult = tp_atr_mult
        self.sl_atr_mult = sl_atr_mult
        self.daily_target_pct = daily_target_pct
        self.base_profit_pct = base_profit_pct
        self.recovery_mode = recovery_mode
        self.consensus_model = consensus_model
        self.gate_config = gate_config or LinearGateConfig()
        self._session_initial_balance: float | None = None
        self._daily_target_reached = False
        self._cycle_count = 0
        self._wins = 0
        self._losses = 0
        self._win_streak = 0
        self._pending_loss_usd = 0.0
        self._last_traded_epoch: int | None = None
        self.logger = logging.getLogger("AETH")

    @property
    def daily_target_reached(self) -> bool:
        """Indica se a meta diaria de lucro ja foi atingida na sessao."""
        return self._daily_target_reached

    def _prefix(self) -> str:
        """Retorna prefixo padronizado de log do ciclo MT5."""
        return f"[c{self._cycle_count}|{self.symbol}]"

    async def evaluate_and_execute(self, candles: list[Candle]) -> LinearPosition | None:
        """Calcula todos os indicadores, consulta Laya e executa ordem a mercado."""
        self._cycle_count += 1
        pfx = self._prefix()
        balance = await self.broker.get_balance()
        if self._session_initial_balance is None:
            self._session_initial_balance = balance
            t_usd = balance * self.daily_target_pct
            self.logger.info(
                "%s SESSAO   | banca=$%.2f | meta=+%.2f%% ($%.2f)", pfx, balance, self.daily_target_pct * 100.0, t_usd
            )
            self.logger.info(
                "%s SESSAO   | alvo=$%.2f | fatia=+%.2f%% | rec=%s",
                pfx,
                balance + t_usd,
                self.base_profit_pct * 100.0,
                self.recovery_mode,
            )
        remaining_profit = (self._session_initial_balance * (1.0 + self.daily_target_pct)) - balance
        if remaining_profit <= 0.0:
            self._daily_target_reached = True
            self.logger.info(
                "%s STOP_WIN | meta=+%.2f%% atingida | banca=$%.2f", pfx, self.daily_target_pct * 100.0, balance
            )
            return None
        candle_epoch = int(candles[-1].epoch)
        if self.gate_config.enabled and self._last_traded_epoch is not None and candle_epoch == self._last_traded_epoch:
            self.logger.info("%s SKIP     | motivo=vela_ja_operada | epoch=%d", pfx, candle_epoch)
            return None
        bid, ask, spread_bps = await self.broker.get_tick_quote(self.symbol)
        self.logger.info("%s OFERTA   | bid=%.2f | ask=%.2f | sp=%.2fbps", pfx, bid, ask, spread_bps)
        resolved_ind_cfg, cycle_settings = build_linear_cycle_settings(self.settings, self.granularity_seconds)
        snap = compute_indicators(candles, resolved_ind_cfg)
        ind_dict = snap.to_dict()
        log_linear_snapshot(self.logger, pfx, snap)
        decision = await self.decider.decide(self.symbol, candles, ind_dict, cycle_settings)
        self.logger.info(
            "%s LAYA     | %s | call=%.2f%% | put=%.2f%% | lat=%.2fms",
            pfx,
            decision.direction.value,
            decision.prob_call * 100.0,
            decision.prob_put * 100.0,
            decision.latency_ms,
        )
        laya_side = LinearSide.LONG if decision.direction is TradeDirection.CALL else LinearSide.SHORT
        logl2_prob_up = (
            self.consensus_model.decide(candles, spread_bps=spread_bps, max_spread_bps=99999.0).prob_up
            if self.consensus_model is not None
            else None
        )
        score_long, side, prob_final, logl2_side = compute_linear_ensemble_side(decision.prob_call, logl2_prob_up)
        if logl2_prob_up is not None:
            self.logger.info(
                "%s ENSEMBLE | laya=%.2f%% | logl2=%.2f%% | comb=%.2f%% | %s",
                pfx,
                decision.prob_call * 100.0,
                logl2_prob_up * 100.0,
                score_long * 100.0,
                side.value,
            )
        entry_ref = ask if side is LinearSide.LONG else bid
        atr_val = float(ind_dict.get("atr_14", 0.0))
        entry_drift_atr = abs(entry_ref - snap.close) / atr_val if atr_val > 0.0 else 0.0
        gate = evaluate_linear_gates(
            config=self.gate_config,
            spread_bps=spread_bps,
            laya_side=laya_side,
            logl2_side=logl2_side,
            ensemble_prob_up=score_long,
            indicators=ind_dict,
            laya_prob_call=decision.prob_call,
            logl2_prob_up=logl2_prob_up,
            entry_drift_atr=entry_drift_atr,
        )
        if not gate.allowed:
            self.logger.info("%s SKIP     | motivo=%s | %s", pfx, gate.reason, gate.detail)
            return None
        if self.gate_config.min_zscore > 0.0:
            z20 = compute_zscore_20(candles)
            if abs(z20) < self.gate_config.min_zscore:
                self.logger.info("%s SKIP     | motivo=zscore_insuficiente | z=%.2f", pfx, z20)
                return None
            side = LinearSide.LONG if z20 < 0.0 else LinearSide.SHORT
            score_long = 0.60 if side is LinearSide.LONG else 0.40
            prob_final = score_long if side is LinearSide.LONG else 1.0 - score_long
        is_long = side is LinearSide.LONG
        dir_label = "CALL" if is_long else "PUT"
        entry = ask if is_long else bid
        tp, sl = compute_linear_tp_sl_prices(
            entry=entry,
            side=side,
            atr_val=atr_val,
            take_profit_bps=self.take_profit_bps,
            stop_loss_bps=self.stop_loss_bps,
            tp_atr_mult=self.tp_atr_mult,
            sl_atr_mult=self.sl_atr_mult,
        )
        profit_1lot, margin_1lot, vmin, vstep, vmax = await self.broker.get_order_sizing_specs(
            self.symbol, side, entry, tp
        )
        order_target_usd, volume_lots, tipo_stake = compute_linear_stake_sizing(
            balance=balance,
            initial_balance=self._session_initial_balance,
            remaining_profit_usd=remaining_profit,
            pending_loss_usd=self._pending_loss_usd,
            base_profit_pct=self.base_profit_pct,
            recovery_mode=self.recovery_mode,
            win_streak=self._win_streak,
            risk_pct=self.risk_pct,
            profit_1lot=profit_1lot,
            margin_1lot=margin_1lot,
            vmin=vmin,
            vstep=vstep,
            vmax=vmax,
        )
        if volume_lots <= 0.0:
            self.logger.info("%s CAP      | lote=0 | teto=5%%_atingido", pfx)
            return None
        self.logger.info(
            "%s STAKE    | %s | pend=$%.2f | alvo=$%.2f | lot=%.3f",
            pfx,
            tipo_stake,
            self._pending_loss_usd,
            order_target_usd,
            volume_lots,
        )
        request = LinearOrderRequest(
            symbol=self.symbol,
            side=side,
            volume_lots=volume_lots,
            entry_price=entry,
            take_profit_price=tp,
            spread_bps=spread_bps,
            signal_probability=prob_final,
            model_version=decision.model_version,
            stop_loss_price=sl,
        )
        pos = await self.broker.open_position(request)
        self._last_traded_epoch = candle_epoch
        self.logger.info(
            "%s ORDEM    | %s (%s) | MERCADO | lot=%.3f | id=%s",
            pfx,
            dir_label,
            pos.side.value,
            pos.volume_lots,
            pos.position_id,
        )
        sl_eff = pos.stop_loss_price if pos.stop_loss_price is not None else sl
        self.logger.info(
            "%s NIVEIS   | in=%.2f | tp=%.2f | sl=%s",
            pfx,
            pos.entry_price,
            pos.take_profit_price,
            f"{sl_eff:.2f}" if sl_eff is not None else "NONE",
        )
        return pos

    async def settle_position(self, position: LinearPosition, reason: str = "horizon_3600s") -> LinearTradeOutcome:
        """Encerra a posicao aberta no preco corrente e atualiza estado de recovery."""
        pfx = self._prefix()
        bid, ask, _ = await self.broker.get_tick_quote(position.symbol)
        exit_price = bid if position.side is LinearSide.LONG else ask
        outcome = await self.broker.close_position(position.position_id, exit_price, reason)
        if outcome.pnl_usd < 0.0:
            self._losses += 1
            self._win_streak = 0
            self._pending_loss_usd += abs(outcome.pnl_usd)
            status = "LOSS"
        else:
            self._wins += 1
            self._win_streak += 1
            self._pending_loss_usd = max(0.0, self._pending_loss_usd - outcome.pnl_usd)
            status = "WIN"
        total = self._wins + self._losses
        wr = (self._wins / total) * 100.0 if total > 0 else 0.0
        dir_label = "CALL" if outcome.side is LinearSide.LONG else "PUT"
        self.logger.info(
            "%s FECHO    | %s | %s | net=%+.2fbps | pnl=$%+.2f",
            pfx,
            status,
            dir_label,
            outcome.net_bps,
            outcome.pnl_usd,
        )
        self.logger.info("%s FECHO    | motivo=%s | id=%s", pfx, outcome.exit_reason, outcome.position_id)
        bal_now = await self.broker.get_balance()
        init_bal = self._session_initial_balance or bal_now
        self.logger.info(
            "%s STATS    | W=%d L=%d WR=%.2f%% | prog=%.2f%% | pend=$%.2f",
            pfx,
            self._wins,
            self._losses,
            wr,
            max(0.0, min(100.0, ((bal_now - init_bal) / (init_bal * self.daily_target_pct)) * 100.0)),
            self._pending_loss_usd,
        )
        return outcome
