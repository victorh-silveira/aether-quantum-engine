"""Integracao do buffer real M5 com cadencia, identidade e executor simulado."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.reconnect_cycle_release import release_trading_cycle_after_reconnect
from src.application.services.orchestrator.trading_cycle_entry import _execute_laya_cycle, run_trading_cycle_if_ready
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.stream_handler import StreamHandler
from tests.unit.application.test_laya_continuous_orchestrator import _EVIDENCIA_PROBE, _m5_candles


@pytest.fixture
def pipeline(monkeypatch):
    """Monta o ciclo real, substituindo somente rede, inferencia e persistencia."""
    bars = _m5_candles()
    clock = [bars[-1].epoch + 300]
    monkeypatch.setattr("time.time", lambda: clock[0])
    stream = StreamHandler(
        MagicMock(), ["R_10"], {"granularity": 86400, "micro_granularity": 300, "mini_granularity": 300}
    )
    stream.micro_candles["R_10"] = bars.copy()
    stream.macro_candles["R_10"] = [replace(bar, close=9000) for bar in bars]
    stream.is_synchronized = True
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.6, 0.6, 0.4, 0.6, 1, {})
    orch = SimpleNamespace(
        anchor="R_10",
        symbols=["R_10"],
        config={"laya": {"execution_mode": "demo_probe"}, "orchestrator": {"signature_boundary_seconds": 300}},
        stream=stream,
        ws=SimpleNamespace(is_running=True),
        state=SimpleNamespace(balance=1000, active_contracts={}),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.8})),
        risk_manager=SimpleNamespace(pending_loss=0.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(return_value=True)),
        logger=MagicMock(),
        is_trading=False,
        running=True,
        _cycle_seq=0,
        _last_evaluated_boundary_epoch=0,
        last_data_signature="",
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.process_redis_settlement_queue", AsyncMock()
    )
    monkeypatch.setattr("src.application.services.orchestrator.trading_cycle_entry.flush_otlp_spans_async", AsyncMock())
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.study_evidence",
        lambda _orch, _decision, window: _EVIDENCIA_PROBE if window.remaining(clock[0]) > 0 else None,
    )
    return orch, clock, bars


@pytest.mark.asyncio
@pytest.mark.parametrize("period", [60, 300])
async def test_shadow_m1_nunca_encaminha_compra(pipeline, monkeypatch, period):
    """A comparação M1 permanece isolada do executor inclusive quando o sinal passaria."""
    orch, clock, bars = pipeline
    orch.config["data_handler"] = {"micro_granularity": period}
    orch.config["laya"]["execution_mode"] = "shadow"
    clock[0] = bars[-1].epoch + period
    capture = AsyncMock()
    monkeypatch.setattr("src.application.services.orchestrator.m1_shadow.capture", capture)
    assert not await _execute_laya_cycle(orch, bars)
    assert capture.await_count == int(period == 60)
    orch.executor.execute_laya_order.assert_not_awaited()
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("idade", [-1, 15])
async def test_sinal_perde_janela_entre_selecao_e_execucao(pipeline, idade):
    """Revalida a idade imediatamente antes de calcular indicadores."""
    orch, clock, bars = pipeline
    clock[0] += idade
    orch.business_instrumentor = MagicMock()
    assert not await _execute_laya_cycle(orch, bars)
    orch.laya.decide.assert_not_awaited()
    orch.business_instrumentor.record_cycle.assert_called_once_with("R_10", is_execution=False, reason="atraso_vela")


@pytest.mark.asyncio
async def test_janela_expira_enquanto_evidencia_e_resolvida(pipeline, monkeypatch):
    """O fim da janela durante a evidência veta a própria pré-cotação."""
    orch, clock, _ = pipeline
    orch.business_instrumentor = MagicMock()

    def evidencia_ao_fim_do_prazo(*_args):
        """Simula leitura do manifesto que ocupa todo o tempo restante."""
        clock[0] += 15
        return _EVIDENCIA_PROBE

    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.study_evidence", evidencia_ao_fim_do_prazo
    )
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_awaited_once()
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()
    orch.business_instrumentor.record_cycle.assert_called_once_with("R_10", is_execution=False, reason="prazo_cotacao")


@pytest.mark.asyncio
@pytest.mark.parametrize("canal", ["broker", "mercado", "stream"])
async def test_ciclo_aguarda_canais_e_stream_sincronizados(pipeline, canal):
    """O bloqueio de conectividade mantém o sinal elegível até o prazo."""
    orch, _, _ = pipeline
    orch.ws.is_running = canal != "broker"
    orch.market_ws = SimpleNamespace(is_running=canal != "mercado")
    orch.stream.is_synchronized = canal != "stream"
    assert not await run_trading_cycle_if_ready(orch)
    assert orch._cycle_block_reason == "stream_sem_sincronia"
    assert orch._last_evaluated_boundary_epoch == 0
    orch.laya.decide.assert_not_awaited()


@pytest.mark.asyncio
async def test_ciclo_aguarda_manutencao_sem_consumir_sinal(pipeline):
    """A janela de manutenção impede a inferência sem avançar a fronteira."""
    orch, _, _ = pipeline
    orch._api_maintenance_until = asyncio.get_running_loop().time() + 30
    assert not await run_trading_cycle_if_ready(orch)
    assert orch._cycle_block_reason == "manutencao"
    assert orch._last_evaluated_boundary_epoch == 0
    orch.laya.decide.assert_not_awaited()


@pytest.mark.asyncio
async def test_ciclo_aguarda_compra_incerta_sem_consumir_sinal(pipeline, monkeypatch):
    """Uma compra persistida e inconclusiva bloqueia o próximo sinal."""
    orch, _, _ = pipeline
    reconciliar = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry_guards.pending_purchase_blocks_cycle", reconciliar
    )
    assert not await run_trading_cycle_if_ready(orch)
    reconciliar.assert_awaited_once_with(orch)
    assert orch._cycle_block_reason == "compra_incerta"
    assert orch._last_evaluated_boundary_epoch == 0
    orch.laya.decide.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_em_sombra_informa_decisao_sem_abrir_compra(pipeline):
    """A decisão permanece observável com o modo padrão de execução."""
    orch, _, _ = pipeline
    del orch.config["laya"]["execution_mode"]
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_awaited_once()
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()
    assert any("motivo=execucao_sombra" in chamada.args[0] for chamada in orch.logger.info.call_args_list)


@pytest.mark.asyncio
async def test_real_stream_m5_snapshot_survives_inference_and_reconnect(pipeline):
    orch, clock, bars = pipeline
    original = orch.laya.decide.return_value

    async def advancing_model(symbol, candles, indicators, config):
        """Simula uma nova vela recebida durante a inferencia."""
        assert candles[-1] == bars[-1]
        assert indicators["close"] == bars[-1].close
        orch.stream.micro_candles["R_10"].append(replace(bars[-1], epoch=clock[0]))
        clock[0] += 300
        return original

    orch.laya.decide.side_effect = advancing_model
    assert not await run_trading_cycle_if_ready(orch)
    orch.executor.execute_laya_order.assert_not_awaited()
    assert orch._last_processed_epoch == bars[-1].epoch
    assert orch._last_evaluated_boundary_epoch == bars[-1].epoch + 300
    # A assinatura foi capturada apos a inferencia; outra vela exige uma nova fronteira.
    release_trading_cycle_after_reconnect(orch)
    orch.stream.micro_candles["R_10"] = bars.copy()
    assert not await run_trading_cycle_if_ready(orch)
    assert orch.laya.decide.await_count == 1
    orch.laya.decide.side_effect = None
    orch.stream.micro_candles["R_10"].append(replace(bars[-1], epoch=clock[0] - 300))
    assert await run_trading_cycle_if_ready(orch)
    assert orch.executor.execute_laya_order.await_args.args[2] == clock[0] - 300


@pytest.mark.asyncio
async def test_warmup_and_same_boundary_do_not_infer(pipeline):
    orch, clock, bars = pipeline
    orch.stream.micro_candles["R_10"] = bars[:50]
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_not_awaited()
    orch.stream.micro_candles["R_10"] = bars
    assert await run_trading_cycle_if_ready(orch)
    assert not await run_trading_cycle_if_ready(orch)
    clock[0] += 300
    assert not await run_trading_cycle_if_ready(orch)
    assert orch.executor.execute_laya_order.await_count == 1
    assert orch.laya.decide.await_count == 1


@pytest.mark.asyncio
async def test_gap_in_recent_context_waits_for_contiguous_m5(pipeline):
    """Exige o aquecimento de 51 velas consecutivas antes de inferir."""
    orch, _, bars = pipeline
    orch.stream.micro_candles["R_10"] = bars[:-3] + bars[-2:]
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_stale_buffer_waits_without_consuming_current_boundary(pipeline):
    """Espera a vela correta mesmo se houver uma vela mais antiga ainda inédita."""
    orch, _, bars = pipeline
    orch.stream.micro_candles["R_10"] = bars[:-1]
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_not_awaited()
    orch.stream.micro_candles["R_10"] = bars
    assert await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_awaited_once()


@pytest.mark.asyncio
async def test_late_startup_signal_skips_before_quote(pipeline):
    """Reproduz a inicialização 233 segundos após o início da vela-alvo."""
    orch, clock, _ = pipeline
    clock[0] += 233
    orch.config["laya"]["skip_policy"] = {"enabled": True, "max_entry_delay_seconds": 30}
    orch.business_instrumentor = MagicMock()
    assert not await run_trading_cycle_if_ready(orch)
    orch.laya.decide.assert_not_awaited()
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()
    skips = [chamada for chamada in orch.logger.info.call_args_list if chamada.args[0].startswith("SKIP |")]
    assert len(skips) == 1 and (skips[0].args[0] % skips[0].args[1:]).endswith("motivo=atraso_vela")


@pytest.mark.asyncio
async def test_invalid_model_probabilities_skip_before_quote(pipeline):
    """Uma resposta inválida nunca chega ao executor."""
    orch, _, _ = pipeline
    orch.laya.decide.side_effect = ValueError("LAYA_RESPONSE par CALL/PUT invalido")
    assert not await run_trading_cycle_if_ready(orch)
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_indicators_and_decision_are_logged_before_quote(pipeline):
    """O atraso da cotação não esconde o sinal já produzido."""
    orch, _, _ = pipeline

    async def quote(*_args, **_kwargs):
        """Confirma a ordem de publicação no caminho real do ciclo."""
        messages = [call.args[0] for call in (*orch.logger.info.call_args_list, *orch.logger.debug.call_args_list)]
        assert any(message.startswith("INDICATORS |") for message in messages)
        assert any(message.startswith("LAYA_DECISION |") for message in messages)
        assert not any("MODELO" in message for message in messages)
        return {"rate": 0.8}

    orch.trade_handler.fetch_proposal_snapshot.side_effect = quote
    assert await run_trading_cycle_if_ready(orch)
    orch.trade_handler.fetch_proposal_snapshot.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original_side", "expected_side", "p_call", "p_put"),
    [
        (TradeDirection.CALL, TradeDirection.PUT, 0.6, 0.4),
        (TradeDirection.PUT, TradeDirection.CALL, 0.4, 0.6),
    ],
)
async def test_demo_inversion_reaches_quote_and_order(pipeline, original_side, expected_side, p_call, p_put):
    """Mantém direção e escore experimentais coerentes até o executor."""
    orch, _, _ = pipeline
    orch.config["trading"] = {"mode": "demo"}
    orch.config["laya"]["invert_direction_demo"] = True
    original = LayaDecision("R_10", original_side, 0.6, p_call, p_put, 0.6, 1, {})
    orch.laya.decide.return_value = original
    assert await run_trading_cycle_if_ready(orch)
    assert orch.trade_handler.fetch_proposal_snapshot.await_args.args[1] is expected_side
    effective = orch.executor.execute_laya_order.await_args.args[0]
    assert (effective.direction, effective.probability) == (expected_side, 0.6)
    assert (effective.prob_call, effective.prob_put) == (p_put, p_call)
    assert original.direction is original_side


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("p_call", "original", "effective"),
    [
        (0.5005, TradeDirection.CALL, TradeDirection.CALL),
        (0.4995, TradeDirection.PUT, TradeDirection.PUT),
        (0.501, TradeDirection.CALL, TradeDirection.PUT),
        (0.499, TradeDirection.PUT, TradeDirection.CALL),
        (0.496, TradeDirection.PUT, TradeDirection.CALL),
        (0.504, TradeDirection.CALL, TradeDirection.PUT),
        (0.5, TradeDirection.CALL, TradeDirection.CALL),
    ],
)
async def test_demo_minority_uses_actual_side_probability(pipeline, p_call, original, effective):
    """Aplica a margem calculada até a cotação e mantém os escores originais."""
    orch, _, _ = pipeline
    orch.config["trading"] = {"mode": "demo"}
    orch.config["laya"]["minority_margin_demo_pp"] = 0.20
    p_put = 1.0 - p_call
    orch.laya.decide.return_value = LayaDecision("R_10", original, max(p_call, p_put), p_call, p_put, 0.5, 1, {})
    assert await run_trading_cycle_if_ready(orch)
    assert orch.trade_handler.fetch_proposal_snapshot.await_args.args[1] is effective
    decision = orch.executor.execute_laya_order.await_args.args[0]
    assert decision.direction is effective
    assert decision.probability == (p_call if effective is TradeDirection.CALL else p_put)
    assert (decision.prob_call, decision.prob_put) == (p_call, p_put)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("band", "margin", "p_call", "effective"),
    [
        (0.8611, 0.0, 0.6, TradeDirection.PUT),
        (0.8612, 0.2, 0.499, TradeDirection.CALL),
        (0.8612, 0.2, 0.501, TradeDirection.PUT),
        (0.8613, 0.2, 0.6, TradeDirection.CALL),
        (0.7, 0.2, 0.5005, TradeDirection.CALL),
        (0.7, 0.2, 0.5, TradeDirection.CALL),
    ],
)
async def test_bollinger_demo_direction_reaches_quote_and_order(pipeline, monkeypatch, band, margin, p_call, effective):
    """Confere ambos os lados do limiar e preserva os escores do modelo."""
    from src.domain.indicators.technical_indicators import compute_indicators

    orch, _, bars = pipeline
    orch.config["trading"] = {"mode": "demo"}
    orch.config["laya"]["minority_bollinger_demo_max"] = 0.8612
    orch.config["laya"]["minority_margin_demo_pp"] = margin
    snapshot = replace(compute_indicators(bars), bollinger_pct_b=band)
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.compute_indicators", lambda *_a, **_k: snapshot
    )
    original = TradeDirection.CALL if p_call >= 0.5 else TradeDirection.PUT
    p_put = 1 - p_call
    orch.laya.decide.return_value = LayaDecision("R_10", original, max(p_call, p_put), p_call, p_put, 0.5, 1, {})
    assert await run_trading_cycle_if_ready(orch)
    assert orch.trade_handler.fetch_proposal_snapshot.await_args.args[1] is effective
    decision = orch.executor.execute_laya_order.await_args.args[0]
    assert decision.direction is effective
    assert decision.probability == (p_call if effective is TradeDirection.CALL else p_put)
    assert (decision.prob_call, decision.prob_put) == (p_call, p_put)
