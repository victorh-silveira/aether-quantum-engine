"""Gerencia conexoes WebSocket assincronas e ciclos de vida de subscricao."""

import asyncio
import logging
from collections import deque
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import websockets

from src.infrastructure.api.deriv_protocol import admit_request, validate_request, validate_response
from src.infrastructure.api.websocket_connect import (
    apply_websocket_connect_defaults,
    connect_wss_with_ip_failover,
)
from src.infrastructure.serialization import fast_json
from src.shared.log_levels import TRACE


class WebSocketManager:
    """Gerencia requisicoes, subscricoes e pings de uma conexao Deriv."""

    def __init__(self, uri: str, ping_interval: int = 15, request_timeout: int = 30):
        """Inicializa o gerenciador com a URI e os limites de tempo."""
        self.uri = uri
        self.ping_interval = ping_interval
        self.request_timeout = request_timeout
        self.ws: websockets.WebSocketClientProtocol | None = None
        self.generation = 0
        self.req_id_counter = 0
        self.callbacks: dict[int, asyncio.Future] = {}
        self.subscriptions: dict[str, Callable] = {}
        self.is_running = False
        self.last_rtt_seconds = 0.0
        self.logger = logging.getLogger("AETH")
        self._connect_in_progress = False
        self._request_history: dict[str, deque[float]] = {"proposal": deque(), "history": deque()}

    async def connect(
        self,
        uri: str | None = None,
        *,
        max_attempts: int = 1,
        open_timeout: float = 20.0,
        retry_delay: float = 3.0,
        retry_backoff: float = 1.5,
        uri_factory=None,
    ):
        """Estabelece a conexao WebSocket com retentativas e inicia tarefas de segundo plano."""
        if self._connect_in_progress:
            self.logger.debug("WSS: Conexao ja em andamento (SingleFlight). Retornando.")
            return
        self._connect_in_progress = True
        try:
            if uri:
                self.uri = uri
            if not self.uri:
                raise ConnectionError("WSS: URI nao definida.")
            attempts = max(1, int(max_attempts))

            delay = max(0.5, float(retry_delay))
            last_err: BaseException | None = None
            attempt = 0
            while True:
                attempt += 1
                self.is_running = False
                if attempt > 1 and uri_factory is not None:
                    self.uri = await uri_factory()
                try:
                    scheme = (urlparse(self.uri).scheme or "").lower()
                    if scheme == "wss":
                        self.ws = await connect_wss_with_ip_failover(
                            self.uri,
                            open_timeout=float(open_timeout),
                            close_timeout=10.0,
                            uri_factory=uri_factory,
                        )
                    else:
                        ws_kwargs = apply_websocket_connect_defaults()
                        self.ws = await websockets.connect(
                            self.uri,
                            open_timeout=float(open_timeout),
                            close_timeout=10.0,
                            **ws_kwargs,
                        )
                    self.is_running = True
                    self.generation += 1
                    self.logger.debug("WSS: Conexao estabelecida com sucesso.")
                    self._listen_task = asyncio.create_task(self._listen())
                    self._ping_task = asyncio.create_task(self._ping_loop())
                    return
                except websockets.InvalidStatus as exc:
                    response = getattr(exc, "response", None)
                    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
                    if status is None and response is not None:
                        status = getattr(response, "status_code", None) or getattr(response, "status", None)
                    if status == 401:
                        if uri_factory is not None and attempt < attempts:
                            last_err = exc
                            self.logger.debug(
                                "WSS: OTP 401 (%d/%d); renovando via uri_factory",
                                attempt,
                                attempts,
                            )
                            await asyncio.sleep(delay)
                            delay = min(delay * float(retry_backoff), 30.0)
                            continue
                        self.uri = ""
                        raise ConnectionError(
                            "WSS: OTP expirado ou reutilizado (HTTP 401). Renove via REST POST /otp."
                        ) from exc
                    last_err = exc
                    if attempt >= attempts:
                        break
                    await asyncio.sleep(delay)
                    delay = min(delay * float(retry_backoff), 30.0)
                except (TimeoutError, ConnectionError, OSError, websockets.WebSocketException) as exc:
                    last_err = exc
                    if attempt >= attempts:
                        break
                    self.logger.debug(
                        "WSS: conexao falhou (%d/%d): %s",
                        attempt,
                        attempts,
                        type(exc).__name__,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * float(retry_backoff), 30.0)
            detail = type(last_err).__name__ if last_err else "erro desconhecido"
            raise ConnectionError(f"WSS: conexao esgotada apos {attempts} tentativas: {detail}") from last_err
        finally:
            self._connect_in_progress = False

    async def close(self):
        """Encerra a conexao WebSocket de forma graciosa."""
        self.is_running = False
        self._fail_pending()
        socket, self.ws = self.ws, None
        for task in (getattr(self, "_listen_task", None), getattr(self, "_ping_task", None)):
            if task is not None and not task.done():
                task.cancel()
        if socket:
            await socket.close()
            self.logger.debug("WSS: Conexao encerrada.")

    def _fail_pending(self):
        """Acorda os solicitantes quando a conexao deixa de responder."""
        pending = tuple(self.callbacks.values())
        self.callbacks.clear()
        for future in pending:
            if not future.done():
                future.set_exception(ConnectionError("WSS: conexao encerrada durante requisicao"))

    async def _listen(self):
        """Loop interno que escuta as mensagens WebSocket recebidas e as roteia."""
        socket = self.ws
        deliveries: set[asyncio.Task] = set()
        active_subscriptions: set[str] = set()
        try:
            async for message in socket:
                if self.ws is not socket:
                    return
                data = fast_json.loads(message)
                if not isinstance(data, dict):
                    continue
                msg_type = data.get("msg_type")
                if not msg_type:
                    if "ohlc" in data:
                        msg_type = "ohlc"
                    if "proposal_open_contract" in data:
                        msg_type = "proposal_open_contract"

                if msg_type != "ping":
                    self.logger.log(TRACE, "WSS: RECV | tipo=%s", msg_type)

                req_id = data.get("req_id")

                matched = type(req_id) is int and req_id in self.callbacks
                subscription = data.get("subscription")
                sub_id = subscription.get("id") if isinstance(subscription, dict) else None
                if matched and isinstance(sub_id, str) and "error" not in data:
                    active_subscriptions.add(sub_id)
                subscribed = isinstance(sub_id, str) and sub_id in active_subscriptions
                if matched:
                    future = self.callbacks.pop(req_id)
                    if not future.done():
                        future.set_result(data)

                if (
                    "error" not in data
                    and (req_id is None or matched or subscribed)
                    and (sub_id is None or subscribed)
                    and isinstance(msg_type, str)
                    and msg_type in self.subscriptions
                ):
                    if len(deliveries) >= 64:
                        raise ConnectionError("WSS: fila de eventos saturada; ressincronização necessária")

                    async def safe_callback(d, m=msg_type):
                        """Executa o callback de forma segura capturando excecoes."""
                        try:
                            if self.ws is socket:
                                await self.subscriptions[m](d)
                        except Exception as e:
                            self.logger.error("WSS: Erro no callback %s: %s", m, e)

                    delivery = asyncio.create_task(safe_callback(data))
                    deliveries.add(delivery)
                    delivery.add_done_callback(deliveries.discard)
        except websockets.ConnectionClosed as exc:
            self.last_disconnect = type(exc).__name__
            self.logger.debug("WSS: Conexao fechada pelo broker: %s", exc)
        except Exception as e:
            self.logger.error("WSS: Erro inesperado: %s", e)
        else:
            self.last_disconnect = f"WSS {socket.close_code}"
            self.logger.debug("WSS: Fluxo encerrado | codigo=%s | motivo=%s", socket.close_code, socket.close_reason)
        finally:
            for delivery in deliveries:
                delivery.cancel()
            if self.ws is socket:
                self.is_running = False
                self._fail_pending()

    async def _ping_loop(self):
        """Loop interno que envia pings periodicos para manter a conexao ativa com timeout estrito."""
        socket = self.ws
        try:
            while self.is_running and self.ws is socket:
                await asyncio.sleep(self.ping_interval)
                if self.is_running and self.ws is socket and socket:
                    try:
                        await self.send({"ping": 1}, timeout=10)
                    except Exception:
                        self.logger.debug("WSS: Ping falhou silenciosamente. Tentando reconectar...")
                        if self.ws is socket:
                            self.is_running = False
                            await socket.close()
        except Exception as e:
            self.logger.error("WSS: Falha critica no loop de ping: %s", e)
            self.is_running = False
            if self.ws is socket and socket:
                asyncio.create_task(socket.close())

    async def send(self, request: dict[str, Any], timeout: int | None = None) -> dict[str, Any]:
        """Envia uma solicitação e valida a resposta correlacionada."""
        if not self.ws or not self.is_running:
            raise ConnectionError("WSS: Impossivel enviar comando. WebSocket nao esta conectado.")

        cmd = next((k for k in request if k != "req_id"), "unknown")
        validate_request(cmd, request)
        loop = asyncio.get_running_loop()
        self._admit_request(cmd, loop.time(), request)
        self.req_id_counter += 1
        req_id = self.req_id_counter
        payload = {**request, "req_id": req_id}
        socket = self.ws
        actual_timeout = timeout or self.request_timeout
        future = loop.create_future()
        self.callbacks[req_id] = future

        started = loop.time()
        self.logger.log(TRACE, "WSS: SEND | operacao=%s | req_id=%d", cmd, req_id)
        try:
            async with asyncio.timeout(actual_timeout):
                await socket.send(fast_json.dumps(payload))
                result = await future
            self.last_rtt_seconds = max(0.001, loop.time() - started)
            return validate_response(cmd, request, result)
        except TimeoutError:
            if cmd != "ping":
                self.logger.debug(
                    "WSS: Timeout na requisicao %s (%s) apos %ss",
                    req_id,
                    cmd,
                    actual_timeout,
                )
            raise
        finally:
            self.callbacks.pop(req_id, None)
            if future.done() and not future.cancelled():
                future.exception()
            else:
                future.cancel()

    def _admit_request(self, cmd: str, now: float, request: dict | None = None) -> None:
        """Limita localmente a frequencia de cotacoes e consultas de historico."""
        admit_request(self._request_history, cmd, now, request)

    def subscribe(self, msg_type: str, callback: Callable):
        """Registra um callback para tipos especificos de mensagens do fluxo.

        Args:
            msg_type (str): O valor do campo 'msg_type' para filtrar.
            callback (Callable): Funcao assincrona a ser chamada com os dados da mensagem.
        """
        self.subscriptions[msg_type] = callback
