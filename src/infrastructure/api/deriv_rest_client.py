"""Cliente REST Deriv (PAT Bearer + OTP para WebSocket)."""

import asyncio
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from src.infrastructure.api.deriv_http import read_http_response


class DerivRestError(Exception):
    """Falha em chamada REST Deriv."""


_TRANSIENT_HTTP = frozenset({429, 502, 503, 504})


@dataclass(frozen=True)
class DerivAccount:
    """Conta Options retornada por GET /trading/v1/options/accounts."""

    account_id: str
    balance: float
    account_type: str
    status: str
    currency: str


@dataclass(frozen=True)
class DerivTradingSession:
    """Sessao pronta para conectar WebSocket autenticado."""

    ws_url: str
    balance: float
    account_id: str
    account_type: str = ""
    currency: str = ""


def _account_type_for_mode(mode: str) -> str:
    """Mapeia modo do motor (demo/live) para account_type da Deriv."""
    m = mode.lower()
    if m in ("live", "real"):
        return "real"
    return "demo"


def select_account(
    accounts: list[DerivAccount],
    mode: str,
    account_id_override: str | None = None,
) -> DerivAccount:
    """Escolhe conta ativa por modo ou ID explicito."""
    want = _account_type_for_mode(mode)
    if account_id_override:
        for acc in accounts:
            if acc.account_id == account_id_override:
                if acc.status != "active" or acc.account_type != want:
                    raise DerivRestError("Conta Deriv inativa ou incompativel com o modo configurado")
                return acc
        raise DerivRestError(f"Conta nao encontrada: {account_id_override}")
    active = [a for a in accounts if a.status == "active" and a.account_type == want]
    if not active:
        tipos = sorted({a.account_type for a in accounts})
        raise DerivRestError(f"Nenhuma conta Deriv tipo={want} (disponiveis: {tipos})")
    return active[0]


def _retry_after_seconds(detail: str, *, attempt: int) -> float:
    """Extrai retry_after do JSON Cloudflare ou usa backoff linear."""
    fallback = min(90.0, 2.0 * float(attempt + 1))
    try:
        parsed = json.loads(detail)
    except (json.JSONDecodeError, TypeError):
        return fallback
    if not isinstance(parsed, dict) or parsed.get("retry_after") is None:
        return fallback
    try:
        return max(1.0, min(float(parsed["retry_after"]), 90.0))
    except (TypeError, ValueError):
        return fallback


class DerivRestClient:
    """HTTP REST para contas e OTP WebSocket."""

    def __init__(
        self,
        *,
        rest_base_url: str,
        deriv_app_id: str,
        access_token: str,
        timeout_seconds: int = 60,
        max_retries: int = 4,
    ):
        self.rest_base_url = rest_base_url.rstrip("/")
        self.deriv_app_id = deriv_app_id
        self.access_token = access_token
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Executa chamada REST autenticada e retorna JSON como dict."""
        url = f"{self.rest_base_url}{path}"
        data = None
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Deriv-App-ID": self.deriv_app_id,
            "Accept": "application/json",
        }
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        return self._send_http(req, retry_safe=method == "GET" or path.endswith("/otp"))

    def _send_http(self, req: urllib.request.Request, *, retry_safe: bool) -> dict[str, Any]:
        """Executa REST com retries apenas para operações que admitem repetição."""
        method = req.get_method()
        attempts = self.max_retries if retry_safe else 1
        last_error = DerivRestError(f"Deriv REST {method} falhou")
        for attempt in range(attempts):
            detail = ""
            retry_after = None
            try:
                raw = read_http_response(req, float(self.timeout_seconds))
            except urllib.error.HTTPError as exc:
                if int(exc.code) not in _TRANSIENT_HTTP:
                    raise DerivRestError(f"Deriv REST {method} HTTP {exc.code}") from exc
                detail = exc.read().decode("utf-8", errors="replace")
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                last_error = DerivRestError(f"Deriv REST {method} HTTP {exc.code}")
            except urllib.error.URLError:
                last_error = DerivRestError(f"Deriv REST {method}: transporte indisponível")
            else:
                try:
                    parsed = json.loads(raw)
                except (ValueError, UnicodeError) as exc:
                    raise DerivRestError(f"Deriv REST {method}: JSON inválido") from exc
                if not isinstance(parsed, dict):
                    raise DerivRestError(f"Deriv REST {method}: envelope inválido")
                return parsed
            if attempt + 1 < attempts:
                time.sleep(
                    _retry_after_seconds(
                        json.dumps({"retry_after": retry_after}) if retry_after else detail, attempt=attempt
                    )
                )
        raise last_error

    async def list_accounts(self) -> list[DerivAccount]:
        """Lista contas Options (GET /trading/v1/options/accounts)."""
        payload = await asyncio.to_thread(
            self._request,
            "GET",
            "/trading/v1/options/accounts",
        )
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise DerivRestError("Campo data ausente em list_accounts")
        out: list[DerivAccount] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            aid = row.get("account_id")
            if not aid:
                continue
            out.append(
                DerivAccount(
                    account_id=str(aid),
                    balance=float(row.get("balance") or 0),
                    account_type=str(row.get("account_type") or ""),
                    status=str(row.get("status") or ""),
                    currency=str(row.get("currency") or "USD"),
                )
            )
        if not out:
            raise DerivRestError("Nenhuma conta retornada pela Deriv")
        return out

    async def request_otp_ws_url(self, account_id: str) -> str:
        """Obtem URL WebSocket com OTP (POST .../accounts/{id}/otp)."""
        path = f"/trading/v1/options/accounts/{urllib.parse.quote(account_id, safe='')}/otp"
        payload = await asyncio.to_thread(self._request, "POST", path)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise DerivRestError("Campo data ausente em otp")
        url = data.get("url")
        if not url or not isinstance(url, str):
            raise DerivRestError("URL WebSocket OTP ausente na resposta")
        gateway = urllib.parse.urlsplit(url)
        if (
            gateway.scheme != "wss"
            or gateway.hostname != "api.derivws.com"
            or gateway.username is not None
            or gateway.path not in {"/trading/v1/options/ws/demo", "/trading/v1/options/ws/real"}
            or not urllib.parse.parse_qs(gateway.query).get("otp")
        ):
            raise DerivRestError("URL WebSocket OTP fora do gateway autorizado")
        return url

    async def post_otp(self, account_id: str) -> str:
        """Renova OTP de uso unico e retorna URL WebSocket autorizada."""
        return await self.request_otp_ws_url(account_id)

    def _request_pat_body(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """REST com Deriv-App-ID + PAT no body (sem Bearer), ex.: bulk-purchase."""
        url = f"{self.rest_base_url}{path}"
        headers = {
            "Deriv-App-ID": self.deriv_app_id,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method=method,
            headers=headers,
        )
        return self._send_http(req, retry_safe=False)

    async def bulk_purchase(
        self,
        *,
        mode: str,
        account_id: str,
        pat_token: str,
        contract_parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Compra via POST bulk-purchase/{demo|real} com PAT por conta (sem Bearer)."""
        lane = "real" if str(mode).lower() in ("live", "real") else "demo"
        path = f"/trading/v1/options/contracts/bulk-purchase/{lane}"
        body = {
            "contract_parameters": dict(contract_parameters),
            "accounts": [{"account_id": str(account_id), "token": str(pat_token)}],
        }
        payload = await asyncio.to_thread(self._request_pat_body, "POST", path, body=body)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise DerivRestError("Campo data ausente em bulk-purchase")
        rows = data.get("transactions")
        if not isinstance(rows, list) or not rows:
            raise DerivRestError("bulk-purchase sem transactions")
        first = rows[0]
        if not isinstance(first, dict):
            raise DerivRestError("transaction bulk-purchase invalida")
        if first.get("error") or first.get("code"):
            raise DerivRestError("bulk-purchase conta rejeitada")
        return first

    async def open_trading_session(
        self,
        mode: str,
        account_id_override: str | None = None,
    ) -> DerivTradingSession:
        """Resolve conta, saldo e URL WS autenticada."""
        accounts = await self.list_accounts()
        account = select_account(accounts, mode, account_id_override)
        ws_url = await self.request_otp_ws_url(account.account_id)
        return DerivTradingSession(
            ws_url=ws_url,
            balance=account.balance,
            account_id=account.account_id,
            account_type=account.account_type,
            currency=account.currency,
        )
