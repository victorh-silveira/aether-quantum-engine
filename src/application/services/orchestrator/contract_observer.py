"""Observação contratual paralela, sem acesso à rota de compra."""

import asyncio
import json
import logging
import time
from hashlib import sha256
from traceback import extract_tb
from typing import Any

from src.application.services.orchestrator.contract_panel import ContractPanel
from src.application.services.orchestrator.contract_quote import prefetch_pair
from src.application.services.orchestrator.contract_signal import Signal, _error_detail, _virtual_start
from src.application.services.orchestrator.engine_supervisor import spawn_background
from src.application.services.orchestrator.laya_sizing import snapshot_demo_sizing
from src.application.services.orchestrator.unified_shadow_runtime import UnifiedShadowRuntime
from src.domain.contract_forecast import contract_features
from src.domain.features.feature_vector import FeatureVector
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_context import rubric_version
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter, reverse_direction_questions
from src.infrastructure.inference.laya_fingerprint import laya_model_version
from src.infrastructure.inference.laya_rubric import contract_questions
from src.infrastructure.m1_shadow_feed import ShadowQuoteDataError, observe, ticks
from src.infrastructure.market.contract_archive import ContractArchive
from src.infrastructure.telemetry.otel_tracer import current_trace_id
from src.presentation.terminal.log_context import bind_log_context, clear_log_context


LOG = logging.getLogger("AETH")


class ShadowQuoteExpiredError(ValueError):
    """Indica que a recotação de leitura não produziu um par atual."""


class Observer:
    """Processa uma decisão de cada vez, com fila de espera de uma posição."""

    def __init__(self, orch: Any, version: str) -> None:
        cfg = orch.config
        laya = cfg["laya"]
        self.account = orch.deriv_account_id
        questions = contract_questions()
        rubric = rubric_version(questions, reverse_direction_questions(questions))
        candidate = laya_model_version(laya["model_id"], laya["model_revision"], cfg, rubric)
        identity = (self.account, version, candidate, rubric, laya["contract_shadow"], "audit-v2")
        self.key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.archive = ContractArchive(cfg["infra"]["timescale"]["dsn"], self.key)
        self.model = LayaDecisionAdapter(
            model_id=laya["model_id"],
            revision=laya["model_revision"],
            device=laya["contract_shadow"]["device"],
            context_candles=laya["context_candles"],
        )
        self.config = cfg
        self.queue: asyncio.Queue[Signal] = asyncio.Queue(maxsize=1)
        self.market = orch.market_ws
        self.broker = orch.ws
        self.authenticated = lambda: orch.trade_handler.laya_demo_account_id
        self.panel: ContractPanel | None = None
        self.settlement: asyncio.Task[None] | None = None
        bm = getattr(orch, "business_metrics", None)
        self._on_payout = bm.runtime.record_quote_payout if bm is not None and hasattr(bm, "runtime") else None
        self.unified_shadow = UnifiedShadowRuntime.from_config(cfg, rubric_version=rubric, rubric_hash=rubric)

    async def bind(self, epoch: int, contract_id: int) -> None:
        """Correlaciona somente compras confirmadas pelo motor operacional."""
        try:
            await self.archive.bind(epoch, contract_id)
            self.unified_shadow.bind_official(epoch, contract_id)
        except Exception as exc:
            LOG.warning("SHADOW_LINK | epoch=%d | erro=%s", epoch, _error_detail(exc))

    async def record_demo_cycle(self, epoch: int, status: str, reason: str | None = None) -> None:
        """Persiste a observação sem interferir na execução demo."""
        try:
            if self.account != self.authenticated():
                raise ValueError("Conta demo não confirmada")
            await self.archive.record_demo_cycle(epoch, status, reason)
        except Exception as exc:
            LOG.warning("SHADOW_DEMO_GAP | epoch=%d | erro=%s", epoch, _error_detail(exc))

    async def run(self) -> None:
        """Isola falhas do observador e retoma pelo último registro confirmado."""
        async with asyncio.TaskGroup() as group:
            while True:
                item = await self.queue.get()
                await self.consume(item, group)

    async def consume(self, item: Signal, group: asyncio.TaskGroup) -> None:
        """Mantém a liquidação concorrente com a próxima inferência."""
        bind_log_context(cycle_id=item.cycle, symbol="R_10", trace_id=item.trace_id)
        try:
            if self.panel is None:
                self.panel = ContractPanel(self.config, self.archive)
                await self.panel.load()
            await self.process(item, self.panel)
            if self.settlement is None and not self.panel.last.get("done", True):
                self.settlement = group.create_task(self._settle_safe(self.panel))
        except Exception as exc:
            if self.settlement is not None:
                await self.settlement
                self.settlement = None
            self.panel = None
            LOG.warning("SHADOW_GAP | epoch=%d | erro=%s", item.epoch, _error_detail(exc))
            cause = exc.__cause__ or exc
            origin = cause.code if isinstance(cause, ShadowQuoteDataError) else extract_tb(cause.__traceback__)[-1].name
            await self.record_gap(item.epoch, f"{type(exc).__name__}:{origin}")
        finally:
            self.queue.task_done()
            clear_log_context()

    async def record_gap(self, epoch: int, reason: str) -> None:
        """Preserva o diagnóstico mesmo sem uma amostra negociável."""
        try:
            await self.archive.record_gap(epoch, reason)
        except Exception as exc:
            LOG.warning("SHADOW_GAP | epoch=%d | persistencia=%s", epoch, _error_detail(exc))

    async def _settle_safe(self, panel: ContractPanel) -> None:
        """Recupera do banco após falha de persistência do simulador."""
        try:
            await self.resolve(panel)
        except Exception as exc:
            self.panel = None
            LOG.warning("SHADOW_GAP | liquidacao=%s", _error_detail(exc))

    async def resolve(self, panel: ContractPanel) -> None:
        """Recupera exatamente os ticks do intervalo congelado antes de liberar o gate."""
        start = panel.last["start"]
        end = start + 60
        await asyncio.sleep(max(0, end + 0.1 - time.time()))
        for _ in range(2):
            try:
                async with asyncio.timeout(3):
                    prices = await ticks(self.market, start + 1, end)
                if prices[0][0] <= start + 2 and prices[-1][0] >= end - 1:
                    break
            except Exception as exc:
                LOG.warning("SHADOW_TICKS | inicio=%d | erro=%s", start, _error_detail(exc))
            await asyncio.sleep(0.25)
        else:
            prices = None
            LOG.warning("SHADOW_GAP | inicio=%d | extremos_ausentes", start)
        await panel.settle(prices)
        self.unified_shadow.settle(int(panel.last.get("epoch", panel.last["start"])), prices)

    async def process(self, item: Signal, panel: ContractPanel) -> None:
        """Revalida a sessão, o prazo e as duas cotações após a liquidação."""
        t = item.epoch
        if panel.finished:
            return
        if self.settlement is None and not panel.last.get("done", True):
            await self.resolve(panel)
        raw_ind = item.indicators if isinstance(item.indicators, FeatureVector) else dict(item.indicators)
        fv = FeatureVector.from_canonical_or_legacy(raw_ind, boundary_epoch=t, feature_timestamp_epoch=float(t))
        features = fv.to_canonical_dict()
        self._check(item)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        async with asyncio.timeout_at(item.deadline):
            alt, recent = await asyncio.gather(
                self.model.decide_contract("R_10", list(item.candles), fv, self.config),
                ticks(self.market, t - 20, t),
                return_exceptions=True,
            )
        if isinstance(alt, BaseException):
            raise alt
        if isinstance(recent, BaseException):
            raise recent
        inputs_s = loop.time() - t0
        quote_started = loop.time()

        async def read_pair() -> dict[str, dict[str, float]]:
            """Solicita só propostas, respeitando o prazo monotônico."""
            async with asyncio.timeout_at(item.deadline):
                return await observe(self.broker, t)

        async def capture(
            prefetched: asyncio.Task[dict[str, dict[str, float]]] | None,
        ) -> tuple[dict[str, dict[str, float]], float, int]:
            """Valida a idade do par no instante em que a fronteira pode ser usada."""
            fresh = await read_pair() if prefetched is None else await prefetched
            self._check(item)
            captured_at = time.time()
            return fresh, captured_at, _virtual_start(fresh["call"], t, captured_at)

        async with prefetch_pair(read_pair, pending_settlement=self.settlement is not None) as prefetched:
            if self.settlement is not None:
                await asyncio.wait_for(asyncio.shield(self.settlement), max(0, item.deadline - loop.time()))
                self.settlement = None
                if self.panel is None:
                    raise RuntimeError("Liquidação incompleta")
            if not await panel.prepare(t):
                return
            self._check(item)
            try:
                pair, now, start = await capture(prefetched)
            except ValueError:
                self._check(item)
                try:
                    pair, now, start = await capture(None)
                except ValueError as exc:
                    raise ShadowQuoteExpiredError("Par de propostas inválido após recotação") from exc
        q = pair["call"]
        pair_s = loop.time() - quote_started
        close = item.candles[-1].close
        x = contract_features(alt.prob_call, alt.prob_put, alt.indicators, close, q["spot"], now - t, recent, start)
        row = {
            "epoch": t,
            "signature": item.signature,
            "original": item.direction,
            "reference_veto": item.reference_veto,
            "demo_losses": item.demo_losses,
            "demo_sizing": item.demo_sizing,
            "original_scores": item.scores,
            "model": alt.model_version,
            "contract_signature": alt.signal_signature,
            "start": start,
            "latency": now - t,
            "pair": pair,
            "close": close,
            "atr": fv.atr_8,
            "features": x,
            "indicators": features,
            "recent": recent,
        }
        t4 = loop.time()
        row["unified_shadow"] = self.unified_shadow.observe_observer_row(row)
        await panel.open(row, item.balance)
        db_s = loop.time() - t4
        LOG.debug(
            "SHADOW_PAIR | epoch=%d | atraso=%.2fs | insumos=%.2fs | pair=%.2fs | db=%.2fs | coorte=%s",
            t,
            now - t,
            inputs_s,
            pair_s,
            db_s,
            self.key[:12],
        )
        LOG.debug(
            "SHADOW_PAYOUT | CALL=%.2f%% | PUT=%.2f%%", 100 * (q["payout"] - 1), 100 * (pair["put"]["payout"] - 1)
        )
        if self._on_payout is not None:
            self._on_payout("R_10", q["ask"], q["payout"])

    def _check(self, item: Signal) -> None:
        """Impede reaproveitar uma observação tardia ou de outra conta."""
        if self.account != self.authenticated() or not self.account:
            raise ValueError("Conta demo não confirmada")
        if asyncio.get_running_loop().time() >= item.deadline or not 0 <= time.time() - item.epoch < 15:
            raise TimeoutError


def submit(
    orch: Any,
    candles: list[Candle],
    indicators: FeatureVector | dict[str, float],
    decision: LayaDecision,
    *,
    reference_veto: str | None = None,
) -> None:
    """Oferece o sinal sem aguardar o observador ou expor métodos de compra à estratégia."""
    cfg = orch.config["laya"]
    if (
        not cfg.get("contract_shadow", {}).get("enabled")
        or cfg.get("execution_mode") != "demo_probe"
        or cfg.get("study_manifest")
    ):
        return
    epoch = candles[-1].epoch + 60
    try:
        worker = vars(orch).get("_contract_observer")
        if worker is None:
            worker = Observer(orch, decision.model_version)
            spawn_background(orch, worker.run(), name="laya-contract-shadow")
            orch._contract_observer = worker
        deadline = asyncio.get_running_loop().time() + epoch + cfg["entry_window_seconds"] - time.time()
        serialized_ind: FeatureVector | tuple[tuple[str, float], ...] = (
            indicators if isinstance(indicators, FeatureVector) else tuple(indicators.items())
        )
        worker.queue.put_nowait(
            Signal(
                epoch,
                orch._active_cycle_id,
                tuple(candles),
                serialized_ind,
                (decision.prob_call, decision.prob_put),
                decision.direction.name,
                decision.signal_signature,
                float(orch.state.balance),
                deadline,
                reference_veto,
                getattr(vars(orch).get("_virtual_loss_state"), "losses", 0),
                snapshot_demo_sizing(orch),
                current_trace_id() or "",
            )
        )
    except asyncio.QueueFull:
        spawn_background(orch, worker.record_gap(epoch, "QueueFull"), name="shadow-gap")
        LOG.warning("SHADOW_GAP | epoch=%d | erro=QueueFull", epoch)
    except Exception as exc:
        LOG.warning("SHADOW_GAP | epoch=%d | erro=%s", epoch, _error_detail(exc))
