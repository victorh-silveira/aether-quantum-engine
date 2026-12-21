"""Comparação causal do gate por vela e por contrato simulado de 60 segundos."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from src.domain.risk.laya_edge import has_positive_edge
from src.domain.risk.laya_stake import demo_stake_sizing


@dataclass(frozen=True, slots=True)
class Pending:
    """Decisão congelada até a chegada dos ticks de liquidação."""

    kind: str
    start: float
    direction: str
    rate: float
    stake: float


def _rates(quotes: dict[str, dict[str, float]], boundary: int, start: float) -> tuple[float, float]:
    """Extrai retornos de um par contemporâneo de propostas M1."""
    call, put = quotes["call"], quotes["put"]
    if any(call[k] != put[k] for k in ("start", "spot", "spot_time")):
        raise ValueError("Propostas divergentes")
    if not boundary <= call["spot_time"] <= call["start"] <= start <= call["spot_time"] + 2:
        raise ValueError("Propostas defasadas")
    for quote in (call, put):
        if not (
            quote["expiry"] == quote["start"] + 60 and 0 < quote["ask"] < quote["payout"] and isfinite(quote["payout"])
        ):
            raise ValueError("Proposta inválida")
    return call["payout"] / call["ask"] - 1, put["payout"] / put["ask"] - 1


class ContractBook:
    """Mantém uma única sequência independente, sem portas para envio de ordens."""

    def __init__(self, config: dict[str, Any], balance: float, *, candidate: bool, fixed: bool) -> None:
        """Configura o gate e o tamanho das entradas simuladas."""
        self._risk = config["risk_management"]
        self._gate = config["laya"]["virtual_loss"]
        self._window = config["laya"]["entry_window_seconds"]
        self._limit = config["orchestrator"]["execution"]["max_adverse_spot_slippage_atr"]
        self._candidate = candidate
        self._fixed = fixed
        self._last = -1
        self._close: float | None = None
        self._debt = 0.0
        self.pending: Pending | None = None
        self.balance = balance
        self.direction = ""
        self.reason = ""
        self.side_vetoes: dict[str, str] = {}
        self.losses = self.trades = 0

    def to_dict(self) -> dict[str, Any]:
        """Exporta o estado de uma política para gravação conjunta com a fronteira."""
        return {
            "candidate": self._candidate,
            "fixed": self._fixed,
            "last": self._last,
            "close": self._close,
            "debt": self._debt,
            "pending": asdict(self.pending) if self.pending else None,
            "balance": self.balance,
            "direction": self.direction,
            "losses": self.losses,
            "trades": self.trades,
        }

    def restore(self, payload: dict[str, Any]) -> None:
        """Restaura a decisão original sem refazer a seleção de direção."""
        if (payload["candidate"], payload["fixed"]) != (self._candidate, self._fixed):
            raise ValueError("Política divergente")
        self._last = payload["last"]
        self._close = payload["close"]
        self._debt = payload["debt"]
        self.pending = Pending(**payload["pending"]) if payload["pending"] else None
        self.balance = payload["balance"]
        self.direction = payload["direction"]
        self.losses = payload["losses"]
        self.trades = payload["trades"]

    def _select(
        self,
        original: str,
        scores: tuple[float, float],
        probabilities: tuple[float, float],
        rates: tuple[float, float],
        move: float,
        lower: tuple[float, float] | None,
    ) -> int | None:
        """Compara retorno estimado entre os lados com limite inferior admissível."""
        options = []
        for i, side in enumerate(("CALL", "PUT")):
            if not self._candidate and side != original:
                continue
            prob = probabilities[i]
            bound = lower[i] if lower is not None else prob
            if not 0 <= bound <= prob <= 1:
                self.side_vetoes[side] = "probabilidade_invalida"
                continue
            if scores[i] < self._gate["demo_min_probability"] and not self._candidate:
                self.side_vetoes[side] = "demo_corte_leve"
                continue
            if rates[i] < self._risk["params"]["min_payout_rate"]:
                self.side_vetoes[side] = "payout_baixo"
                continue
            if not has_positive_edge(bound, rates[i], self._risk["kelly"]["min_edge"]):
                self.side_vetoes[side] = "breakeven_payout" if not self._candidate else "edge_conservador"
                continue
            if (move if i == 0 else -move) < -self._limit:
                self.side_vetoes[side] = "derrapagem_adversa"
                continue
            options.append((prob * (1 + rates[i]) - 1, side == original, i))
        return max(options)[2] if options else None

    def step(
        self,
        boundary: int,
        close: float,
        atr: float,
        original: str,
        scores: tuple[float, float],
        probabilities: tuple[float, float],
        quotes: dict[str, dict[str, float]],
        start: float,
        *,
        lower: tuple[float, float] | None = None,
        reference_veto: str | None = None,
        demo_losses: int | None = None,
        demo_sizing: tuple[float, float, bool] | None = None,
    ) -> str:
        """Avalia uma única fronteira após a liquidação da simulação anterior."""
        self.side_vetoes = {}
        self.reason = "pendente_ou_repetida"
        if self.pending or boundary <= self._last:
            return "SKIP"
        if self._close is not None:
            won = close > self._close if self.direction == "CALL" else close < self._close
            self.losses = 0 if won or boundary != self._last + 60 else self.losses + 1
            self._close = None
        self._last = boundary
        self.reason = "fora_da_janela"
        if not 0 <= start - boundary < self._window:
            return "SKIP"
        self.direction = original
        if demo_losses is not None and not self._candidate:
            self.losses = demo_losses
        if reference_veto and not self._candidate:
            self.reason = reference_veto
            return "SKIP"
        virtual = self.losses < self._gate["threshold"]
        if not self._candidate and virtual:
            self._close = close
            self.reason = "fechamento"
            return "VIRTUAL"
        self.reason = "proposta_invalida"
        try:
            rates = _rates(quotes, boundary, start)
            spot = quotes["call"]["spot"]
            if not all(isfinite(v) and v > 0 for v in (close, atr, spot)):
                return "SKIP"
        except (KeyError, TypeError, ValueError):
            return "SKIP"
        probs = probabilities if self._candidate else scores
        index = self._select(original, scores, probs, rates, (spot - close) / atr, lower if self._candidate else None)
        if index is None:
            self.reason = self.side_vetoes.get(original, "sem_lado_elegivel")
            return "SKIP"
        self.direction = ("CALL", "PUT")[index]
        balance, debt, initial = self.balance, self._debt, self.trades == 0
        if not self._candidate and not self._fixed and demo_sizing is not None:
            balance, debt, initial = demo_sizing
        stake = demo_stake_sizing(
            balance,
            rates[index],
            self._risk,
            "demo_probe",
            probs[index],
            self._risk["params"]["stake_min"],
            pending_loss=debt,
            initial=initial,
            formal_study=self._fixed,
        ).stake
        if not stake:
            self.reason = "stake_inviavel"
            return "SKIP"
        self.reason = "ticks"
        kind = "VIRTUAL" if virtual else "TRADE"
        self.pending = Pending(kind, start, self.direction, rates[index], stake)
        return kind

    def settle(self, prices: list[tuple[int, float]] | None) -> float | None:
        """Liquida pelos extremos observados ou descarta após esgotar a recuperação."""
        row = self.pending
        if row is None:
            return None
        if prices is None:
            self.losses = 0
            self.pending = None
            self.reason = "inconclusivo"
            return None
        valid = [(t, p) for t, p in prices if row.start < t <= row.start + 60]
        if not valid or valid[0][0] > row.start + 2 or valid[-1][0] < row.start + 59:
            return None
        if not all(isfinite(p) and p > 0 for _, p in valid) or any(
            a[0] >= b[0] for a, b in zip(valid, valid[1:], strict=False)
        ):
            return None
        delta = valid[-1][1] - valid[0][1]
        won = delta > 0 if row.direction == "CALL" else delta < 0
        self.reason = "WIN" if won else "LOSS"
        self.pending = None
        if row.kind == "VIRTUAL":
            self.losses = 0 if won else self.losses + 1
            return 0.0
        self.losses = 0
        self.trades += 1
        profit = round(row.rate * row.stake, 2) if won else -row.stake
        self.balance = round(self.balance + profit, 2)
        if not self._fixed:
            self._debt = max(0.0, round(self._debt - profit, 2))
        return profit
