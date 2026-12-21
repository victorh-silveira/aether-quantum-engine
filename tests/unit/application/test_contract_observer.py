"""Cobertura completa do observador contratual paralelo sem acesso a compras."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.application.services.orchestrator.contract_observer import Observer, Signal, _error_detail, submit
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.shared.paths import repo_path


def _cfg(**shadow_overrides):
    cfg = json.loads(repo_path("config", "settings.json").read_text())
    cfg["laya"]["contract_shadow"] = {**cfg["laya"]["contract_shadow"], **shadow_overrides}
    return cfg


def _candle(epoch=1200, close=100.0):
    return Candle(symbol="R_10", time=epoch, epoch=epoch, open=close, high=close + 0.5, low=close - 0.5, close=close)


def _decision(version="laya@rev"):
    return LayaDecision("R_10", TradeDirection.CALL, 0.55, 0.55, 0.45, 0.55, 10.0, {"atr_14": 1.0}, version, "sig")


def _signal(epoch=1260, deadline=99999999.0):
    return Signal(
        epoch=epoch,
        cycle=1,
        candles=(_candle(epoch - 120), _candle(epoch - 60)),
        indicators=(("atr_14", 1.0),),
        scores=(0.55, 0.45),
        direction="CALL",
        signature="sig",
        balance=1000.0,
        deadline=deadline,
    )


def _make_observer(cfg=None, acct="DOT1"):
    orch = SimpleNamespace(
        config=cfg or _cfg(),
        deriv_account_id=acct,
        market_ws=object(),
        ws=object(),
        trade_handler=SimpleNamespace(laya_demo_account_id=acct),
    )
    with (
        patch("src.application.services.orchestrator.contract_observer.ContractArchive") as arc_cls,
        patch("src.application.services.orchestrator.contract_observer.LayaDecisionAdapter") as ad_cls,
    ):
        arc_cls.return_value = AsyncMock()
        ad_cls.return_value = SimpleNamespace(decide_contract=AsyncMock(return_value=_decision()))
        obs = Observer(orch, "laya@rev")
    return obs, orch


@pytest.mark.asyncio
async def test_bind_success_and_error():
    obs, orch = _make_observer()
    await obs.bind(1260, 42)
    obs.archive.bind.assert_awaited_once_with(1260, 42)
    obs.archive.bind.side_effect = RuntimeError("db")
    await obs.bind(1260, 43)
    await obs.record_demo_cycle(1260, "pending")
    obs.archive.record_demo_cycle.assert_awaited_once_with(1260, "pending", None)
    obs.archive.record_demo_cycle.side_effect = RuntimeError("db")
    await obs.record_demo_cycle(1260, "skipped")
    orch.trade_handler.laya_demo_account_id = "different"
    await obs.record_demo_cycle(1260, "skipped")
    assert obs.archive.record_demo_cycle.await_count == 2


@pytest.mark.asyncio
async def test_persistencia_do_diagnostico_da_lacuna():
    obs, _ = _make_observer()
    await obs.record_gap(1260, "TimeoutError")
    obs.archive.record_gap.assert_awaited_once_with(1260, "TimeoutError")
    obs.archive.record_gap.side_effect = RuntimeError("db")
    await obs.record_gap(1320, "QueueFull")


@pytest.mark.asyncio
async def test_consume_error_and_settle_safe():
    obs, _ = _make_observer()
    panel = SimpleNamespace(last={"done": False, "start": 100}, finished=False, load=AsyncMock(), settle=AsyncMock())

    async def _fail_process(item, p):
        raise RuntimeError("boom")

    with (
        patch("src.application.services.orchestrator.contract_observer.ContractPanel", return_value=panel),
        patch.object(obs, "process", side_effect=_fail_process),
    ):
        async with asyncio.TaskGroup() as group:
            obs.queue.put_nowait(_signal())
            await obs.queue.get()
            obs.settlement = group.create_task(asyncio.sleep(0))
            await obs.consume(_signal(), group)
    assert obs.panel is None and obs.settlement is None

    obs.panel = SimpleNamespace(last={"done": True}, finished=False)
    with patch.object(obs, "process", side_effect=_fail_process):
        async with asyncio.TaskGroup() as group:
            obs.queue.put_nowait(_signal())
            await obs.queue.get()
            obs.settlement = None
            await obs.consume(_signal(), group)
    assert obs.panel is None

    obs.panel = SimpleNamespace(last={"done": True}, finished=False)
    with patch.object(obs, "process", new=AsyncMock()):
        async with asyncio.TaskGroup() as group:
            obs.queue.put_nowait(_signal())
            await obs.queue.get()
            await obs.consume(_signal(), group)
    assert obs.settlement is None

    obs.panel = panel
    with patch.object(obs, "resolve", side_effect=RuntimeError("settle-fail")):
        await obs._settle_safe(panel)
    assert obs.panel is None

    obs.panel = panel
    with patch.object(obs, "resolve", new=AsyncMock()):
        await obs._settle_safe(panel)
    assert obs.panel is panel


@pytest.mark.asyncio
async def test_consume_creates_settlement_task_and_run_loop():
    obs, _ = _make_observer()
    panel = SimpleNamespace(last={"done": False, "start": 100}, finished=False, load=AsyncMock())
    obs.queue.put_nowait(_signal())

    with (
        patch("src.application.services.orchestrator.contract_observer.ContractPanel", return_value=panel),
        patch.object(obs, "process", new=AsyncMock()),
        patch.object(obs, "resolve", new=AsyncMock()),
    ):
        task = asyncio.create_task(obs.run())
        await asyncio.wait_for(obs.queue.join(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert obs.settlement is not None


@pytest.mark.asyncio
async def test_resolve_branches():
    obs, _ = _make_observer()
    panel = SimpleNamespace(last={"start": 100}, settle=AsyncMock())
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=200.0),
        patch("src.application.services.orchestrator.contract_observer.asyncio.sleep", new=AsyncMock()),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(101, 1.0), (160, 2.0)]),
        ),
    ):
        await obs.resolve(panel)
    panel.settle.assert_awaited_once_with([(101, 1.0), (160, 2.0)])

    panel.settle.reset_mock()
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=200.0),
        patch("src.application.services.orchestrator.contract_observer.asyncio.sleep", new=AsyncMock()),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(side_effect=RuntimeError("err")),
        ),
    ):
        await obs.resolve(panel)
    panel.settle.assert_awaited_once_with(None)

    panel.settle.reset_mock()
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=200.0),
        patch("src.application.services.orchestrator.contract_observer.asyncio.sleep", new=AsyncMock()),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(110, 1.0), (120, 2.0)]),
        ),
    ):
        await obs.resolve(panel)
    panel.settle.assert_awaited_once_with(None)


@pytest.mark.asyncio
async def test_process_branches_and_check():
    obs, orch = _make_observer()
    item = _signal(epoch=1260, deadline=99999999.0)

    panel_done = SimpleNamespace(finished=True, last={"done": True})
    await obs.process(item, panel_done)

    pair = {
        "call": {"start": 1265, "expiry": 1325, "spot": 100.2, "spot_time": 1264, "ask": 1.0, "payout": 1.8},
        "put": {"start": 1265, "expiry": 1325, "spot": 100.2, "spot_time": 1264, "ask": 1.0, "payout": 1.8},
    }
    panel_open = SimpleNamespace(
        finished=False, last={"done": False, "start": 1200}, prepare=AsyncMock(return_value=False), open=AsyncMock()
    )
    with (
        patch.object(obs, "resolve", new=AsyncMock()) as res_mock,
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
        ),
        patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock(return_value=pair)),
    ):
        await obs.process(item, panel_open)
    res_mock.assert_awaited_once()
    panel_open.open.assert_not_awaited()
    obs.panel = None
    async with asyncio.TaskGroup() as group:
        obs.settlement = group.create_task(asyncio.sleep(0))
        with (
            patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
            patch(
                "src.application.services.orchestrator.contract_observer.ticks",
                new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
            ),
            patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock(return_value=pair)),
            pytest.raises(RuntimeError, match="Liquidação incompleta"),
        ):
            await obs.process(item, panel_open)

    obs.panel = panel_open
    async with asyncio.TaskGroup() as group:
        obs.settlement = group.create_task(asyncio.sleep(0))
        with (
            patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
            patch(
                "src.application.services.orchestrator.contract_observer.ticks",
                new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
            ),
            patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock(return_value=pair)),
        ):
            await obs.process(item, panel_open)
    assert obs.settlement is None

    obs.panel = panel_open
    panel_open.prepare = AsyncMock(return_value=True)
    panel_open.last = {"done": True}
    obs._on_payout = MagicMock()
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
        ),
        patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock(return_value=pair)),
    ):
        await obs.process(item, panel_open)
    panel_open.open.assert_awaited_once()
    obs._on_payout.assert_called_once_with("R_10", 1.0, 1.8)

    stale_pair = {"call": {**pair["call"], "spot_time": 1200}, "put": {**pair["put"], "spot_time": 1200}}
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
        ),
        patch(
            "src.application.services.orchestrator.contract_observer.observe", new=AsyncMock(return_value=stale_pair)
        ),
        pytest.raises(ValueError, match="Par de propostas inválido após recotação"),
    ):
        await obs.process(item, panel_open)

    orch.trade_handler.laya_demo_account_id = "OTHER"
    with pytest.raises(ValueError, match="Conta demo não confirmada"):
        obs._check(item)

    orch.trade_handler.laya_demo_account_id = "DOT1"
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1280.0),
        pytest.raises(TimeoutError),
    ):
        obs._check(item)


@pytest.mark.asyncio
async def test_submit_branches():
    orch = SimpleNamespace(config=_cfg(enabled=False))
    submit(orch, [_candle()], {"atr_14": 1.0}, _decision())
    assert not hasattr(orch, "_contract_observer")

    cfg = _cfg(enabled=True)
    cfg["laya"]["execution_mode"] = "demo_probe"
    cfg["laya"].pop("study_manifest", None)
    orch = SimpleNamespace(
        config=cfg,
        deriv_account_id="DOT1",
        market_ws=object(),
        ws=object(),
        trade_handler=SimpleNamespace(laya_demo_account_id="DOT1"),
        _active_cycle_id=1,
        state=SimpleNamespace(balance=1000.0),
        logger=MagicMock(),
    )
    fake_worker = SimpleNamespace(queue=asyncio.Queue(maxsize=1), run=AsyncMock(), record_gap=AsyncMock())
    with (
        patch("src.application.services.orchestrator.contract_observer.Observer", return_value=fake_worker),
        patch("src.application.services.orchestrator.contract_observer.spawn_background") as spawn_mock,
    ):
        submit(orch, [_candle(1200)], {"atr_14": 1.0}, _decision())
        submit(orch, [_candle(1260)], {"atr_14": 1.0}, _decision())
    assert _error_detail(TimeoutError()) == "TimeoutError"
    assert _error_detail(ValueError("  linha 1\n  linha 2  ")) == "ValueError: linha 1 linha 2"
    assert len(_error_detail(RuntimeError("x" * 200))) == len("RuntimeError: ") + 120
    assert spawn_mock.call_count == 2
    fake_worker.record_gap.assert_called_once_with(1320, "QueueFull")
    del orch._contract_observer
    with patch("src.application.services.orchestrator.contract_observer.Observer", side_effect=RuntimeError("db")):
        submit(orch, [_candle(1320)], {"atr_14": 1.0}, _decision())
    assert not hasattr(orch, "_contract_observer")


@pytest.mark.asyncio
async def test_process_sobrepoe_cotacao_sem_abrir_antes_da_liquidacao():
    obs, _ = _make_observer()
    item = _signal(epoch=1260, deadline=99999999.0)
    gate = asyncio.Event()
    settled = False
    pair = {
        "call": {"start": 1265, "expiry": 1325, "spot": 100.2, "spot_time": 1264, "ask": 1.0, "payout": 1.8},
        "put": {"start": 1265, "expiry": 1325, "spot": 100.2, "spot_time": 1264, "ask": 1.0, "payout": 1.8},
    }
    panel = SimpleNamespace(finished=False, last={"done": True}, prepare=AsyncMock(return_value=True), open=AsyncMock())
    obs.panel = panel

    async def _slow_settle():
        nonlocal settled
        await gate.wait()
        settled = True

    async def _fake_observe(_ws, _boundary):
        assert not settled
        panel.open.assert_not_awaited()
        gate.set()
        return pair

    async def _fake_ticks(*_args):
        assert not settled
        return [(1250, 100.0), (1255, 100.1)]

    async with asyncio.TaskGroup() as group:
        obs.settlement = group.create_task(_slow_settle())
        with (
            patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
            patch(
                "src.application.services.orchestrator.contract_observer.ticks",
                side_effect=_fake_ticks,
            ),
            patch("src.application.services.orchestrator.contract_observer.observe", side_effect=_fake_observe),
        ):
            await obs.process(item, panel)

    assert settled
    panel.open.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [False, True])
async def test_preparacao_recota_antes_da_abertura(fresh):
    obs, _ = _make_observer()
    now = 1265.0

    async def preparar(_epoch):
        nonlocal now
        now = 1267.0
        return True

    panel = SimpleNamespace(finished=False, last={"done": True}, prepare=preparar, open=AsyncMock())
    call = {"start": 1265, "spot": 100.2, "spot_time": 1264, "payout": 1.8}
    renewed = dict(call, start=1267, spot_time=1267) if fresh else call
    observe = AsyncMock(side_effect=[{"call": call, "put": call}, {"call": renewed, "put": renewed}])
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", side_effect=lambda: now),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
        ),
        patch("src.application.services.orchestrator.contract_observer.observe", new=observe),
    ):
        if fresh:
            await obs.process(_signal(), panel)
            assert panel.open.await_args.args[0]["pair"]["call"] == renewed
        else:
            with pytest.raises(ValueError, match="Par de propostas inválido após recotação"):
                await obs.process(_signal(), panel)
            panel.open.assert_not_awaited()
    assert observe.await_count == 2


def test_coorte_isola_politica_do_shadow():
    a, _ = _make_observer()
    b, _ = _make_observer(_cfg(days=29))
    c, _ = _make_observer()
    assert a.key == c.key != b.key


@pytest.mark.asyncio
async def test_coleta_desfecho_demo_sem_enviar_ordens(monkeypatch):
    from src.application.services.orchestrator import laya_study_cycle

    obs, orch = _make_observer()
    orch._contract_observer = obs
    orch.logger = MagicMock()
    tasks = []
    monkeypatch.setattr(
        laya_study_cycle, "spawn_background", lambda _orch, coro, **_kwargs: tasks.append(asyncio.create_task(coro))
    )

    laya_study_cycle.record_study_cycle(orch, 1260, "skipped", reason="breakeven_payout")
    laya_study_cycle.record_study_cycle(orch, 1320, "pending", study_id="demo-live")
    laya_study_cycle.record_study_cycle(orch, 1320, "filled", 42, recovered=True, study_id="demo-live")
    laya_study_cycle.record_study_cycle(orch, 1380, "pending", study_id="formal")
    await asyncio.gather(*tasks)

    assert [call.args for call in obs.archive.record_demo_cycle.await_args_list] == [
        (1260, "skipped", "breakeven_payout"),
        (1320, "pending", None),
    ]
    obs.archive.bind.assert_awaited_once_with(1320, 42)


def test_inicio_da_deriv_um_segundo_a_frente():
    from src.application.services.orchestrator.contract_observer import _virtual_start

    assert _virtual_start({"start": 1266, "spot_time": 1265}, 1260, 1265.9) == 1266
    assert _virtual_start({"start": 1266, "spot_time": 1266}, 1260, 1265.9) == 1266
    with pytest.raises(ValueError, match="Proposta defasada"):
        _virtual_start({"start": 1275, "spot_time": 1274}, 1260, 1274.9)
    with pytest.raises(ValueError, match="Proposta defasada"):
        _virtual_start({"start": 1267, "spot_time": 1266}, 1260, 1265.9)


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["inference", "ticks"])
async def test_erro_dos_insumos_nao_chega_a_cotacao(failing):
    obs, _ = _make_observer()
    panel = SimpleNamespace(finished=False, last={"done": True}, open=AsyncMock())
    data = AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)])
    failed = data if failing == "ticks" else obs.model.decide_contract
    failed.side_effect = ValueError("insumo")
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch("src.application.services.orchestrator.contract_observer.ticks", new=data),
        patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock()) as quote,
        pytest.raises(ValueError, match="insumo"),
    ):
        await obs.process(_signal(), panel)
    quote.assert_not_awaited()


@pytest.mark.asyncio
async def test_recota_par_invalido_antes_de_abrir():
    from src.infrastructure.m1_shadow_feed import ShadowQuoteDataError

    obs, _ = _make_observer()
    panel = SimpleNamespace(finished=False, last={"done": True}, prepare=AsyncMock(return_value=True), open=AsyncMock())
    call = {"start": 1265, "spot": 100.2, "spot_time": 1264, "payout": 1.8}
    quotes = AsyncMock(side_effect=[ShadowQuoteDataError("janela_da_proposta"), {"call": call, "put": call}])
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch(
            "src.application.services.orchestrator.contract_observer.ticks",
            new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
        ),
        patch("src.application.services.orchestrator.contract_observer.observe", new=quotes),
    ):
        await obs.process(_signal(), panel)
    assert quotes.await_count == 2
    panel.open.assert_awaited_once()


@pytest.mark.asyncio
async def test_insumos_sao_concorrentes():
    obs, _ = _make_observer()
    panel = SimpleNamespace(finished=False, last={"done": True}, prepare=AsyncMock(return_value=False))
    market_ready = asyncio.Event()

    async def infer(*_args):
        await market_ready.wait()
        return _decision()

    async def market(*_args):
        market_ready.set()
        return [(1250, 100.0), (1255, 100.1)]

    obs.model.decide_contract.side_effect = infer
    with (
        patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
        patch("src.application.services.orchestrator.contract_observer.ticks", side_effect=market),
    ):
        await asyncio.wait_for(obs.process(_signal(), panel), 1)
    panel.prepare.assert_awaited_once()


@pytest.mark.asyncio
async def test_gap_preserva_codigo_da_recotacao():
    from src.application.services.orchestrator.contract_observer import ShadowQuoteExpiredError
    from src.infrastructure.m1_shadow_feed import ShadowQuoteDataError

    obs, _ = _make_observer()
    obs.panel = SimpleNamespace()

    async def fault(*_args):
        try:
            raise ShadowQuoteDataError("janela_da_proposta")
        except ShadowQuoteDataError as exc:
            raise ShadowQuoteExpiredError("Par inválido") from exc

    async with asyncio.TaskGroup() as group:
        obs.queue.put_nowait(_signal())
        item = obs.queue.get_nowait()
        with patch.object(obs, "process", side_effect=fault):
            await obs.consume(item, group)
    obs.archive.record_gap.assert_awaited_once_with(1260, "ShadowQuoteExpiredError:janela_da_proposta")


@pytest.mark.asyncio
async def test_prazo_do_shadow_nao_cancela_liquidacao_ja_iniciada():
    obs, _ = _make_observer()
    panel = SimpleNamespace(finished=False, last={"done": True}, open=AsyncMock())
    obs.panel = panel
    release = asyncio.Event()
    loop = asyncio.get_running_loop()
    async with asyncio.TaskGroup() as group:
        task = group.create_task(release.wait())
        obs.settlement = task
        try:
            with (
                patch("src.application.services.orchestrator.contract_observer.time.time", return_value=1265.0),
                patch(
                    "src.application.services.orchestrator.contract_observer.ticks",
                    new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
                ),
                patch("src.application.services.orchestrator.contract_observer.observe", new=AsyncMock()) as quote,
                pytest.raises(TimeoutError),
            ):
                await obs.process(_signal(deadline=loop.time() + 0.05), panel)
            assert not task.done()
            quote.assert_awaited_once()
            panel.open.assert_not_awaited()
        finally:
            release.set()


@pytest.mark.asyncio
async def test_prefetch_defasado_e_renovado_apos_liquidacao():
    """Preserva a janela e descarta uma proposta que envelheceu na espera."""
    obs, _ = _make_observer()
    now = 1264.0
    read = asyncio.Event()
    panel = SimpleNamespace(finished=False, last={"done": True}, prepare=AsyncMock(return_value=True), open=AsyncMock())
    obs.panel = panel
    old = {"start": 1264, "spot_time": 1264, "spot": 100.2, "payout": 1.8}
    fresh = dict(old, start=1267, spot_time=1267)

    async def settle():
        nonlocal now
        await read.wait()
        now = 1267.0

    async def quote(*_args):
        if not read.is_set():
            read.set()
            return {"call": old, "put": old}
        return {"call": fresh, "put": fresh}

    async with asyncio.TaskGroup() as group:
        obs.settlement = group.create_task(settle())
        with (
            patch("src.application.services.orchestrator.contract_observer.time.time", side_effect=lambda: now),
            patch("src.application.services.orchestrator.contract_observer.observe", side_effect=quote) as proposals,
            patch(
                "src.application.services.orchestrator.contract_observer.ticks",
                new=AsyncMock(return_value=[(1250, 100.0), (1255, 100.1)]),
            ),
        ):
            await obs.process(_signal(), panel)
    assert proposals.await_count == 2
    assert panel.open.await_args.args[0]["pair"]["call"] == fresh


@pytest.mark.asyncio
async def test_prefetch_pendente_e_cancelado_na_saida():
    """Uma leitura especulativa não sobrevive à fronteira descartada."""
    from src.application.services.orchestrator.contract_quote import prefetch_pair

    started = asyncio.Event()

    async def quote():
        started.set()
        await asyncio.Event().wait()

    async with prefetch_pair(quote, pending_settlement=True) as task:
        await started.wait()
        assert task is not None
    assert task.cancelled()
