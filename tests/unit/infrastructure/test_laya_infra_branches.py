"""Regressões de recuperação com recursos locais ou opcionais ausentes."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import websockets

from src.domain.models.trade import TradeDirection
from src.infrastructure.api import (
    deriv_credentials,
    deriv_pat_binding as binding,
    websocket_connect,
)
from src.infrastructure.api.deriv_protocol import DerivRejectedError, response_rows
from src.infrastructure.api.websocket_manager import WebSocketManager
from src.infrastructure.handlers.history_fetch import fetch_paginated_candle_history, parse_history_fetch_config
from src.infrastructure.handlers.stream_handler import StreamHandler
from src.infrastructure.handlers.stream_reconnect import _schedule_profit_audit, execute_stream_reconnect
from src.infrastructure.handlers.stream_sync_start import sync_triple_candle_history
from src.infrastructure.handlers.tick_buffer import TickBuffer
from src.infrastructure.handlers.trade_handler_requests import build_proposal_request
from src.infrastructure.state.json_state_store import JsonStateStore
from src.infrastructure.state.redis_state_store import RedisStateStore
from src.infrastructure.state.state_manager import StateManager
from src.infrastructure.telemetry import otel_auto


def test_payload_multiplier_omite_parametros_opcionais_ausentes():
    """Uma proposta mínima de multiplicador não herda parâmetros de outra operação."""
    payload = build_proposal_request("R_10", TradeDirection.CALL, 1, {"contract_type": "MULTIPLIER"})
    assert payload["multiplier"] == 100
    assert not {"barrier", "cancellation", "limit_order", "duration"} & payload.keys()
    payload = build_proposal_request(
        "R_10", TradeDirection.PUT, 1, {"contract_type": "MULTIPLIER", "cancellation": "5m"}
    )
    assert payload["cancellation"] == "5m" and "limit_order" not in payload


@pytest.mark.asyncio
async def test_snapshot_local_minimo_nao_herda_risco_nem_sessao(tmp_path):
    """Snapshots sem risco e com risco vazio podem ser salvos após restauração parcial."""
    store = JsonStateStore(tmp_path / "estado.json")
    await store.save_state_bundle(snapshot={"balance": 10})
    await store.save_state_bundle(snapshot={"risk": {"pending_loss": {}}})
    assert await store.get_hash("state:risk") == {}
    await store.save_state_bundle(snapshot={"risk": {}}, session_target_win=2)
    assert await store.get_string("session:target_win") == "2.0"


@pytest.mark.asyncio
async def test_redis_reutiliza_conexao_e_nao_envia_hash_vazio():
    """Uma restauração vazia não dispara HSET inválido nem cria outra conexão."""
    store = RedisStateStore(url="redis://fixture")
    client = SimpleNamespace(hset=AsyncMock())
    store._client = client
    assert await store._redis() is client
    await store.set_hash("risk", {})
    client.hset.assert_not_awaited()


def test_ticks_continuam_sem_acelerador_e_reset_de_buffer_incompleto(monkeypatch):
    """A queda do acelerador opcional preserva ingestão e fechamento em Python."""
    monkeypatch.setattr("src.infrastructure.handlers.tick_buffer.create_native_ring_buffer", lambda **_: None)
    buffer = TickBuffer(["R_10"])
    buffer.record_tick("R_10", 1_000, 100)
    buffer._bar_stats.clear()
    stats = buffer.on_bar_close("R_10", 0)
    assert stats is not None and not buffer._live["R_10"]
    buffer._live.clear()
    buffer.reset_live_accumulators()
    assert buffer._last_tick_monotonic == 0


def test_balance_cached_ignora_variacao_inferior_a_tolerancia():
    """Ruído subcentavo não modifica o snapshot de saldo."""
    manager = StateManager()
    manager.mirror_balance(100)
    manager.mirror_balance(100.001)
    assert manager.read_cached_balance() == 100


def test_credencial_sem_bloco_api_e_env_novo(tmp_path, monkeypatch):
    """Configuração parcial usa ausência explícita e grava o identificador em arquivo novo."""
    monkeypatch.delenv("AETHER_DERIV_APP_ID", raising=False)
    monkeypatch.delenv("DERIV_APP_ID", raising=False)
    assert deriv_credentials.resolve_deriv_app_id(config={"api_config": None}, repo_root=tmp_path) == ""
    path = deriv_credentials.persist_deriv_app_id(tmp_path, "fixture-id")
    assert path.read_text(encoding="utf-8") == "AETHER_DERIV_APP_ID=fixture-id\n"
    assert deriv_credentials.resolve_deriv_app_id(config={"api_config": {}}, repo_root=tmp_path) == ""


def test_otel_sem_exportador_e_instrumentadores_ja_ativos(monkeypatch):
    """Uma sessão sem endpoint reaproveita instrumentadores previamente instalados."""
    monkeypatch.setattr(otel_auto, "_STATE", {"initialized": False})
    monkeypatch.setattr(otel_auto, "resolve_otlp_traces_endpoint", lambda _: None)
    provider = MagicMock()
    monkeypatch.setattr(otel_auto, "TracerProvider", lambda **_: provider)
    monkeypatch.setattr(otel_auto.trace, "set_tracer_provider", MagicMock())
    instrument = MagicMock()
    for name in ("HTTPXClientInstrumentor", "AsyncPGInstrumentor", "RedisInstrumentor", "LoggingInstrumentor"):
        monkeypatch.setattr(
            otel_auto,
            name,
            lambda: SimpleNamespace(is_instrumented_by_opentelemetry=True, instrument=instrument),
        )
    assert otel_auto.configure_otel_auto_instrumentation()
    instrument.assert_not_called()
    provider.add_span_processor.assert_not_called()


def test_pat_binding_rejeita_entradas_incompletas_e_candidatos_nao_confirmados(tmp_path, monkeypatch):
    """Configurações vazias ou malformadas não se tornam um binding confirmado."""
    assert binding.parse_deriv_pat("pat_fixture|pat_outro") == ("pat_fixture|pat_outro", None)
    path = binding.binding_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({binding.pat_fingerprint("pat_fixture"): {"app_id": " "}}), encoding="utf-8")
    assert binding.load_binding(tmp_path, "pat_fixture") is None
    path.write_text("[]", encoding="utf-8")
    binding.save_binding(tmp_path, "pat_fixture", "teste")
    assert binding.load_binding(tmp_path, "pat_fixture") == "teste"
    config = tmp_path / "config"
    config.mkdir()
    (config / "deriv_pat_app_id").write_text("# ignorado", encoding="utf-8")
    assert binding.read_config_app_id(tmp_path) == ""
    (config / "deriv_pat_app_id.candidates").write_text("# comentário\n\nprimeiro\nsegundo\n", encoding="utf-8")
    monkeypatch.delenv("AETHER_DERIV_APP_ID", raising=False)
    monkeypatch.delenv("DERIV_APP_ID", raising=False)
    monkeypatch.delenv("AETHER_DERIV_APP_ID_CANDIDATES", raising=False)
    probe = MagicMock(side_effect=[False, True])
    monkeypatch.setattr(binding, "probe_accounts_ok", probe)
    assert binding.discover_app_id_for_pat("pat_nova", tmp_path) == "segundo"
    assert probe.call_count == 2


@pytest.mark.asyncio
async def test_socket_fechado_nao_reabre_futures_concluidas():
    """O fechamento repetido não toca futures que já receberam resposta."""
    manager = WebSocketManager("")
    future = asyncio.get_running_loop().create_future()
    future.set_result({"ping": 1})
    manager.callbacks[1] = future
    await manager.close()
    assert await future == {"ping": 1}
    assert manager.callbacks == {}


@pytest.mark.asyncio
async def test_ping_resposta_com_future_concluida_nao_reentrega():
    """Uma resposta atrasada não substitui o resultado já concluído."""
    manager = WebSocketManager("")
    future = asyncio.get_running_loop().create_future()
    future.set_result("primeira")
    manager.callbacks[1] = future

    class Socket:
        """Produz um único ping sem acesso à rede."""

        close_code = 1000
        close_reason = "fixture"

        def __aiter__(self):
            """Retorna o iterador assíncrono da resposta gravada."""
            return self

        async def __anext__(self):
            """Encerra o iterador após o evento gravado."""
            if getattr(self, "sent", False):
                raise StopAsyncIteration
            self.sent = True
            return json.dumps({"msg_type": "ping", "req_id": 1})

    manager.ws = Socket()
    manager.is_running = True
    await manager._listen()
    assert await future == "primeira"


@pytest.mark.asyncio
async def test_ping_interrompido_por_troca_de_socket(monkeypatch):
    """A reconexão durante o intervalo não envia ping no socket novo."""
    manager = WebSocketManager("")
    manager.ws = SimpleNamespace(close=AsyncMock())
    manager.is_running = True
    manager.send = AsyncMock()

    async def reconnect(_):
        manager.ws = SimpleNamespace(close=AsyncMock())
        manager.is_running = False

    monkeypatch.setattr("src.infrastructure.api.websocket_manager.asyncio.sleep", reconnect)
    await manager._ping_loop()


@pytest.mark.asyncio
async def test_failover_com_um_unico_endereco(monkeypatch):
    """Um destino IPv4 válido completa o handshake sem novas tentativas."""
    socket = object()
    monkeypatch.setattr(websocket_connect, "_ordered_targets", lambda *_, **__: [("127.0.0.1", 443)])
    monkeypatch.setattr(websocket_connect, "_connect_one_ip", AsyncMock(return_value=socket))
    assert await websocket_connect.connect_wss_with_ip_failover("wss://fixture") is socket


def test_colecao_rejeitada_e_configuracao_de_historico_embutida():
    """Respostas de erro não viram coleção vazia e configuração embutida é suportada."""
    with pytest.raises(DerivRejectedError):
        response_rows({"error": {"code": "fixture"}}, "portfolio", "contracts")
    assert parse_history_fetch_config({})["max_retries"] >= 1
    _schedule_profit_audit(SimpleNamespace(), reason="fixture")


@pytest.mark.asyncio
async def test_sincronia_sem_ativos_e_backfill_sem_delay(monkeypatch):
    """Ausência de ativos não impede preparar assinaturas e um backfill não exige pausa."""
    ws = SimpleNamespace(is_running=True, subscribe=MagicMock(), send=AsyncMock())
    handler = StreamHandler(ws, [], {"micro_granularity": 300})
    monkeypatch.setattr("src.infrastructure.handlers.stream_sync_start.subscribe_candle_streams", AsyncMock())
    await sync_triple_candle_history(handler, AsyncMock())
    handler.symbols = ["R_10"]
    handler.micro_candles["R_10"] = []
    handler._fetch_symbol_history = AsyncMock(return_value=0)
    monkeypatch.setattr("src.infrastructure.handlers.stream_sync_start._resolve_sync_targets", lambda _: (0, 0, 0))
    monkeypatch.setattr(
        "src.infrastructure.handlers.stream_sync_start.parse_history_fetch_config",
        lambda _: {"symbol_delay": 0, "worker_delay_seconds": 0},
    )
    await sync_triple_candle_history(handler, AsyncMock())
    monkeypatch.setattr(
        "src.infrastructure.handlers.stream_handler.parse_history_fetch_config",
        lambda _: {"symbol_delay": 0},
    )
    await handler.ensure_cluster_history(2, timeframe="micro")


@pytest.mark.asyncio
async def test_falha_socket_publico_nao_audita_conta_autenticada(monkeypatch):
    """Erro ao reconectar o canal público conserva o canal de trading."""
    market = SimpleNamespace(is_running=True, ws=None, connect=AsyncMock(side_effect=OSError("offline")))
    orch = SimpleNamespace(
        market_ws=market,
        ws=SimpleNamespace(),
        config={},
        running=True,
        _stream_ready_mono=0,
        trade_handler=SimpleNamespace(schedule_profit_table_audit=MagicMock()),
    )
    stream = SimpleNamespace(ws=market, is_synchronized=True, candle_callback=AsyncMock())
    assert not await execute_stream_reconnect(orch, stream)
    orch.trade_handler.schedule_profit_table_audit.assert_not_called()


@pytest.mark.asyncio
async def test_status_http_direto_sem_response_e_ping_obsoleto(monkeypatch):
    """Um erro HTTP direto conserva a recusa sem exigir o envelope de resposta."""
    manager = WebSocketManager("wss://fixture")
    error = websockets.InvalidStatus(SimpleNamespace(status_code=503))
    error.status_code = 503
    monkeypatch.setattr(
        "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover", AsyncMock(side_effect=error)
    )
    with pytest.raises(ConnectionError):
        await manager.connect(max_attempts=1)
    old = SimpleNamespace(close=AsyncMock())
    manager.ws = old
    manager.is_running = True

    async def replace_and_fail(*_, **__):
        manager.ws = SimpleNamespace(close=AsyncMock())
        raise OSError("reconectado")

    monkeypatch.setattr("src.infrastructure.api.websocket_manager.asyncio.sleep", AsyncMock())
    manager.send = AsyncMock(side_effect=replace_and_fail)
    await manager._ping_loop()
    old.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_falha_intervalo_ping_nao_fecha_socket_novo(monkeypatch):
    """Falha no temporizador não encerra um socket que já substituiu o anterior."""
    manager = WebSocketManager("")
    old = SimpleNamespace(close=AsyncMock())
    manager.ws = old
    manager.is_running = True

    async def replace_and_fail(_):
        manager.ws = SimpleNamespace(close=AsyncMock())
        raise OSError("temporizador")

    monkeypatch.setattr("src.infrastructure.api.websocket_manager.asyncio.sleep", replace_and_fail)
    await manager._ping_loop()
    old.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_historico_pagina_intermediaria_sem_delay():
    """Três páginas sem pausa preservam ordenação e alcançam a contagem solicitada."""
    cfg = parse_history_fetch_config({"api_config": {}})
    cfg.update(chunk_size=1, chunk_delay=0)
    pages = [
        {"candles": [{"epoch": epoch, "open": 100, "high": 101, "low": 99, "close": 100}]} for epoch in (900, 600, 300)
    ]
    ws = SimpleNamespace(send=AsyncMock(side_effect=pages))
    rows = await fetch_paginated_candle_history(
        ws, symbol="R_10", granularity=300, target=3, fetch_cfg=cfg, logger=MagicMock()
    )
    assert [row.epoch for row in rows] == [300, 600, 900]


@pytest.mark.asyncio
async def test_callback_enfileirado_na_sessao_antiga_nao_chega_ao_consumidor():
    """Um evento aceito antes da reconexão não modifica o estado da sessão nova."""
    manager = WebSocketManager("")
    callback = AsyncMock()
    manager.subscriptions["tick"] = callback

    class Socket:
        """Entrega um evento e substitui a sessão antes do callback."""

        close_code = 1000
        close_reason = "fixture"

        def __aiter__(self):
            """Retorna o fluxo gravado."""
            return self

        async def __anext__(self):
            """Substitui o socket na exaustão sem suspender o event loop."""
            if getattr(self, "sent", False):
                manager.ws = object()
                await asyncio.sleep(0)
                raise StopAsyncIteration
            self.sent = True
            return json.dumps({"msg_type": "tick", "tick": {"quote": 100}})

    manager.ws = Socket()
    manager.is_running = True
    await manager._listen()
    await asyncio.sleep(0)
    callback.assert_not_awaited()
