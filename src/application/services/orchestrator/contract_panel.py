"""Carteiras contratuais em sombra, com treino causal e confirmação congelada."""

import asyncio
import logging
from typing import Any

from src.domain.contract_forecast import fit_contract
from src.domain.services.contract_coverage import window_coverage
from src.domain.services.contract_gate import ContractBook
from src.domain.services.contract_report import report
from src.infrastructure.market.contract_comparison import compare_demo_cycles, compare_official
from src.shared.settings_io import resolve_timescale_dsn


DAY = 86400
LOG = logging.getLogger("AETH")
Row = dict[str, Any]


def _train(rows: list[Row], boundary: int) -> Any:
    """Elimina lacunas e amostras ainda não liquidadas antes do corte."""
    history = [
        (r["start"], tuple(r["features"]), r["y"]) for r in rows if r["y"] is not None and r["start"] + 60 < boundary
    ]
    return fit_contract(history, boundary)


class ContractPanel:
    """Usa um registro atômico por fronteira para retomar a simulação."""

    def __init__(self, config: Row, archive: Any) -> None:
        self.config = config
        self.policy = config["laya"]["contract_shadow"]
        self.archive = archive
        self.last: Row = {}
        self.books: dict[str, ContractBook] = {}
        self.predict: Any = None
        self.finished = False

    async def load(self) -> None:
        """Recupera o último estado sem reavaliar a escolha congelada."""
        self.last = await self.archive.latest() or {}
        for key, data in self.last.get("books", {}).items():
            book = ContractBook(self.config, data["balance"], candidate=data["candidate"], fixed=data["fixed"])
            book.restore(data)
            self.books[key] = book

    async def prepare(self, epoch: int) -> bool:
        """Treina uma vez por versão e encerra a coleta depois da segunda janela."""
        if self.finished:
            return False
        if not self.last:
            return True
        start = self.last["validation"]
        end = start + (2 * self.policy["days"] + self.policy["gap_days"]) * DAY
        if epoch >= end:
            await self._finish(start, end)
            self.finished = True
            return False
        if self.predict is None and epoch >= start:
            rows = await self.archive.rows(self.last["first"], start, training=True)
            try:
                self.predict = await asyncio.to_thread(_train, rows, start)
            except ValueError:
                await self.archive.finish(
                    {"status": "inconclusivo", "reason": "treino_insuficiente", "automatic_promotion": False}
                )
                self.finished = True
                LOG.warning("SHADOW_REPORT | treino_insuficiente")
                return False
            LOG.info("SHADOW_FIT | corte=%d | amostras=%d", start, len(rows))
        return epoch > self.last["epoch"]

    async def _finish(self, start: int, end: int) -> None:
        """Audita os dois períodos sem promover a política ou habilitar ordens."""
        rows = await self.archive.rows(start, end)
        paired = [r for r in rows if r.get("reference") is not None and r.get("candidate") is not None]
        result = await asyncio.to_thread(report, paired, start, self.policy)
        result["official"] = await compare_official(resolve_timescale_dsn(self.config["infra"]["timescale"]), rows)
        result["parity"] = compare_demo_cycles(rows, result["official"])
        for window in result.get("windows", []):
            window["audit_coverage"] = window_coverage(rows, window["start"], window["end"])
        result["protocol"] = self.policy["protocol"]
        result["source"] = "ticks_demo"
        result["status"] = (
            "inconclusivo" if result["official"]["unresolved"] or result["official"]["missing"] else result["status"]
        )
        await self.archive.finish(result)
        LOG.info("SHADOW_REPORT | status=%s | pares=%d", result["status"], len(paired))

    async def open(self, row: Row, balance: float) -> None:
        """Persiste o sinal antes de observar qualquer preço futuro."""
        t = row["epoch"]
        first = self.last.get("first", t)
        start = (first // DAY + 1 + self.policy["training_days"]) * DAY
        days = self.policy["days"] * DAY
        second = start + days + self.policy["gap_days"] * DAY
        phase = 1 if start <= t < start + days else 2 if t >= second else 0
        initial = self.last.get("initial", balance)
        row.update(first=first, validation=start, initial=initial, phase=phase, done=False)
        if not self.books or self.last.get("phase") != phase:
            names = ("reference", "candidate") if phase else ("reference",)
            self.books = {
                name + suffix: ContractBook(self.config, initial, candidate=name == "candidate", fixed=bool(suffix))
                for name in names
                for suffix in ("", "_fixed")
            }
        if phase:
            row["forecast"] = self.predict(tuple(row["features"]))
            row["development_brier"] = self.predict.metrics
        self._evaluate(row)
        self.last = row
        await self._save()

    def _evaluate(self, row: Row) -> None:
        """Executa as duas políticas sobre o mesmo par cotado e instante causal."""
        forecast = row.get("forecast", {})
        probabilities = forecast.get("logistic_l2", row["original_scores"])
        for key, book in self.books.items():
            previous_losses = book.losses
            kind = book.step(
                row["epoch"],
                row["close"],
                row["atr"],
                row["original"],
                tuple(row["original_scores"]),
                probabilities,
                row["pair"],
                row["start"],
                lower=forecast.get("lower"),
                reference_veto=row.get("reference_veto"),
                demo_losses=row.get("demo_losses"),
                demo_sizing=row.get("demo_sizing"),
            )
            side = book.direction
            scores = forecast["logistic_l2"] if key.startswith("candidate") else row["original_scores"]
            row[key] = {
                "kind": kind,
                "reason": book.reason,
                "side_vetoes": dict(book.side_vetoes),
                "losses": book.losses,
                "losses_before_step": previous_losses,
                "demo_losses": row.get("demo_losses"),
                "choice": side,
                "side": side if kind == "TRADE" else None,
                "stake": book.pending.stake if book.pending else 0,
                "score": scores[int(side == "PUT")],
                "latency": row["latency"],
                "inverted": side != row["original"],
                "win": None,
                "pnl": 0.0,
                "fixed": 0.0,
            }
        if not forecast:
            return
        a = row["candidate"]
        LOG.info(
            "SHADOW_SELECTION | epoch=%d | %s | lado=%s | motivo=%s", row["epoch"], a["kind"], a["choice"], a["reason"]
        )
        for i, side in enumerate(("CALL", "PUT")):
            p = forecast["logistic_l2"][i]
            q = row["pair"][side.lower()]
            LOG.info(
                "SHADOW_EV | %s | p=%.2f%% | limite=%.2f%% | EV=%.2f%%",
                side,
                100 * p,
                100 * forecast["lower"][i],
                100 * (p * q["payout"] / q["ask"] - 1),
            )

    async def settle(self, prices: list[tuple[int, float]] | None) -> None:
        """Mantém lacunas distintas de empate e do retorno zero de um veto."""
        row = self.last
        row.update(done=True, y=None)
        if prices:
            delta = prices[-1][1] - prices[0][1]
            row.update(y=int(delta > 0) - int(delta < 0), entry=prices[0], exit=prices[-1])
        for key, book in self.books.items():
            item = row[key]
            pnl = book.settle(prices)
            item.update(losses=book.losses, outcome=book.reason)
            if item["kind"] == "TRADE":
                item.update(pnl=pnl, win=None if pnl is None else pnl > 0, settled_at=row["start"] + 60)
        for name in ("candidate", "reference"):
            if name in row:
                row[name]["fixed"] = row[name + "_fixed"]["pnl"]
        if row["phase"]:
            LOG.info(
                "SHADOW_SETTLE | epoch=%d | y=%s | perdas=%d/2", row["epoch"], row["y"], self.books["candidate"].losses
            )
        await self._save()

    async def _save(self) -> None:
        """Grava o marcador de consumo junto com as carteiras."""
        self.last["books"] = {k: v.to_dict() for k, v in self.books.items()}
        await self.archive.save(self.last)
