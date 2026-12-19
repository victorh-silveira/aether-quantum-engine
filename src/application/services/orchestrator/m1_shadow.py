"""Comparação M1 em memória, isolada da carteira e das ordens."""

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.domain.m1_shadow_models import Features, Forecast, fit_models
from src.domain.m1_shadow_stats import report
from src.domain.services.m1_shadow_book import ShadowBook
from src.infrastructure.m1_shadow_feed import observe, ticks


@dataclass(frozen=True)
class Sample:
    """Sinal causal e par de propostas demo de um dólar."""

    boundary: int
    close: float
    direction: str
    features: Features
    atr: float
    spot: float
    start: int
    call: float
    put: float


def label(row: Sample, prices: list[tuple[int, float]]) -> int:
    """Estima o contrato pelo primeiro tick posterior e último até a expiração."""
    valid = [(t, p) for t, p in prices if row.start < t <= row.start + 60]
    if not valid or valid[0][0] > row.start + 2 or valid[-1][0] < row.start + 59:
        raise ValueError("Extremos do contrato ausentes")
    delta = valid[-1][1] - valid[0][1]
    return int(delta > 0) - int(delta < 0)


class Panel:
    """Congela o ajuste antes do teste e mantém carteiras independentes."""

    def __init__(
        self, config: dict[str, Any], balance: float, training: list[tuple[int, Features, int]] | None = None
    ) -> None:
        """Recebe rótulos históricos opcionais ou reserva as primeiras quatro semanas."""
        self.history = list(training or [])
        if any(a[0] >= b[0] for a, b in zip(self.history, self.history[1:], strict=False)):
            raise ValueError("Treino fora de ordem")
        self.predict = self._fit() if training else None
        self.pending: deque[Sample] = deque()
        self.boundaries: list[int] = []
        names = ("laya", "laya_calibrated", "logistic_l2", "gaussian_nb")
        self.config = config
        self.initial = balance
        self.books = {name: ShadowBook(config, balance) for name in names}
        self.profits: dict[str, list[float]] = {name: [] for name in names}
        self.errors = dict.fromkeys(names, 0.0)
        self.counts = dict.fromkeys(names, 0)
        self.hits = dict.fromkeys(names, 0)
        self.peaks = dict.fromkeys(names, 0.0)
        self.limit = config["orchestrator"]["execution"]["max_adverse_spot_slippage_atr"]

    def _fit(self) -> Callable[[Features], Forecast]:
        """Separa o dia UTC do vetor de atributos."""
        return fit_models([(x, y) for _, x, y in self.history], [t // 86400 for t, _, _ in self.history])

    def record(self, row: Sample, prices: list[tuple[int, float]]) -> None:
        """Reproduz a sequência em ordem temporal sem retroalimentar os modelos."""
        t = row.boundary
        y = label(row, prices)
        if self.predict is None:
            if self.history and t <= self.history[-1][0]:
                raise ValueError("Fronteira repetida")
            if not self.history or t < self.history[0][0] + 28 * 86400:
                self.history.append((t, row.features, y))
                return
            self.predict = self._fit()
            if t <= self.history[-1][0] + 75:
                return
        if t <= self.history[-1][0] + 75 or (self.boundaries and t <= self.boundaries[-1]):
            raise ValueError("Sobreposição temporal")
        forecasts = self.predict(row.features)
        forecasts["laya"] = row.features[0], row.features[1]
        self.boundaries.append(t)
        first = self.boundaries[0]
        start = first + (-first % 86400)
        if t in (start, start + 29 * 86400):
            self.books = {name: ShadowBook(self.config, self.initial) for name in self.books}
        for name, book in self.books.items():
            profit = 0.0
            if name in forecasts and not start + 28 * 86400 <= t < start + 29 * 86400:
                call, put = forecasts[name]
                up = row.direction == "CALL" if name.startswith("laya") or call == put else call > put
                score = call if up else put
                won = y == (1 if up else -1)
                self.counts[name] += 1
                self.hits[name] += int(won)
                self.errors[name] += (score - int(won)) ** 2
                slip = (row.spot - row.close) * (1 if up else -1)
                profit = book.step(
                    t,
                    row.close,
                    "CALL" if up else "PUT",
                    score,
                    (row.call if up else row.put) - 1,
                    won=won,
                    allowed=self.limit <= 0 or (row.atr > 0 and slip <= self.limit * row.atr),
                )
                self.peaks[name] = max(self.peaks[name], book.drawdown)
            self.profits[name].append(profit)

    def summary(self) -> dict[str, Any]:
        """Separa acurácia probabilística, exposição e resultado simulado."""
        result: dict[str, Any] = {**report(self.profits, self.boundaries)}
        result["models"] = {
            name: {
                "signals": n,
                "brier": self.errors[name] / n if n else None,
                "hits": self.hits[name],
                "trades": sum(p != 0 for p in self.profits[name]),
                "wins": sum(p > 0 for p in self.profits[name]),
                "drawdown": self.peaks[name],
                "pnl": sum(self.profits[name]),
            }
            for name, n in self.counts.items()
        }
        return result


async def capture(orch: Any, boundary: int, snapshot: Any, decision: Any, balance: float) -> None:
    """Cota antes de buscar os desfechos vencidos. Nunca chama a rota de compra."""
    if not getattr(getattr(orch, "trade_handler", None), "laya_demo_account_id", "") or not balance > 0:
        return
    panel = getattr(orch, "_m1_panel", None)
    if panel is None:
        panel = orch._m1_panel = Panel(orch.config, balance)
    try:
        async with asyncio.timeout(max(0, boundary + 15 - time.time())):
            pair = await observe(orch.ws, boundary)
        q = pair["call"]
        if q["start"] >= boundary + 15 or time.time() >= boundary + 15:
            raise ValueError("Proposta tardia")
        x = (
            decision.prob_call,
            decision.prob_put,
            snapshot.ema_spread_atr,
            snapshot.rsi_14 / 100,
            snapshot.efficiency_ratio,
            snapshot.body_atr * snapshot.candle_dir,
        )
        panel.pending.append(
            Sample(
                boundary,
                snapshot.close,
                decision.direction.name,
                x,
                snapshot.atr_14,
                q["spot"],
                int(q["start"]),
                q["payout"],
                pair["put"]["payout"],
            )
        )
        orch.logger.info("SHADOW_M1 | t=%d | CALL=%.2f | PUT=%.2f", boundary, q["payout"], pair["put"]["payout"])
        while panel.pending[0].start + 60 < boundary:
            row = panel.pending.popleft()
            async with asyncio.timeout(5):
                prices = await ticks(orch.market_ws, row.start, row.start + 60)
            await asyncio.to_thread(panel.record, row, prices)
            orch.logger.info("SHADOW_M1 | treino=%d | teste=%d", len(panel.history), len(panel.boundaries))
            if len(panel.boundaries) % 1440 == 1:
                summary = await asyncio.to_thread(panel.summary)
                orch.logger.info("SHADOW_M1 | candidatos=%s", ",".join(summary["candidates"]) or "nenhum")
                for name, data in summary["models"].items():
                    orch.logger.info(
                        "SHADOW_M1 | %s | sinais=%d | acertos=%d | DD=%.2f%%",
                        name,
                        data["signals"],
                        data["hits"],
                        100 * data["drawdown"],
                    )
                    orch.logger.info(
                        "SHADOW_M1 | %s | n=%d | win=%d | pnl=%.2f | %s",
                        name,
                        data["trades"],
                        data["wins"],
                        data["pnl"],
                        summary["status"],
                    )
    except (ValueError, RuntimeError, OSError) as exc:
        orch.logger.warning("SHADOW_M1 | lacuna=%d | tipo=%s", boundary, type(exc).__name__)
