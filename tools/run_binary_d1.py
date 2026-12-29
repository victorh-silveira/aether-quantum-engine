"""Executor CLI de Opcoes Binarias D1 em Bolsas Reais (Mean-Reversion + Laya + Paroli 3x)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import websockets

from src.domain.decision.linear_gates import compute_zscore_20
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.linear_order import H1_INDICATOR_OVERRIDES
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.api.deriv_pat_session import DerivPatSession
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter
from tools.train_mt5_forex import fetch_candles, fetch_candles_mt5


PUBLIC_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
KELLY_QUARTER_PCT = 0.0418
MAX_STAKE_PCT = 0.05

_MT5_INDEX_FALLBACK: dict[str, str] = {
    "OTC_NDX": "US Tech 100",
    "OTC_DJI": "Wall Street 30",
    "OTC_GDAXI": "Germany 40",
    "OTC_N225": "Japan 225",
    "OTC_FTSE": "UK 100",
    "OTC_SPC": "US SP 500",
}


class _CycleFormatter(logging.Formatter):
    """Delimita inicio e fim de cada ciclo sem quebras internas."""

    def format(self, record: logging.LogRecord) -> str:
        """Formata registro inserindo marcadores de inicio e fim de ciclo."""
        rendered = super().format(record)
        msg = record.getMessage()
        tag = msg.split(" ", 1)[0] if msg.startswith("[c") else ""
        if " PRECO    |" in msg:
            return f"\n{f' INICIO {tag} '.center(74, '=')}\n{rendered}"
        if any(m in msg for m in (" SKIP     |", " ORDEM    |", " ERRO     |")):
            return f"{rendered}\n{f' FIM {tag} '.center(74, '=')}"
        return rendered


def _load_dotenv_into_env(env_path: Path = Path(".env")) -> None:
    """Carrega variaveis de .env sem sobrescrever variaveis ja definidas no ambiente."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip()
        if k and k not in os.environ:
            os.environ[k] = val.strip().strip('"').strip("'")


def _parse_symbols(symbols_csv: str) -> list[str]:
    """Extrai lista unica de simbolos mantendo ordem de declaracao."""
    items = [s.strip() for s in symbols_csv.split(",") if s.strip()]
    return list(dict.fromkeys(items or ["OTC_NDX", "OTC_DJI", "OTC_GDAXI", "OTC_N225", "OTC_FTSE"]))


async def _load_d1_candles(symbol: str, target: int = 250) -> list[Candle]:
    """Coleta velas D1 fechadas via Deriv WSS publico com fallback para MT5 local."""
    try:
        candles = await fetch_candles(symbol=symbol, granularity=86400, target=target, recv_timeout=10.0)
        if len(candles) >= 60:
            return candles
    except Exception as exc:
        logging.getLogger("AETH_BIN").debug("WSS candles fallback para MT5 (%s): %s", symbol, exc)
    mt5_sym = _MT5_INDEX_FALLBACK.get(symbol, symbol)
    return fetch_candles_mt5(symbol=mt5_sym, granularity=86400, target=target)


async def _query_proposal(
    ws_url: str,
    symbol: str,
    contract_type: str,
    stake: float,
    duration_days: int,
) -> tuple[str | None, float, float, str]:
    """Consulta proposal ao vivo na Deriv WSS e retorna (id, ask, roi, erro)."""
    req = {
        "proposal": 1,
        "amount": round(stake, 2),
        "basis": "stake",
        "contract_type": contract_type,
        "currency": "USD",
        "duration": int(duration_days),
        "duration_unit": "d",
        "underlying_symbol": symbol,
    }
    async with websockets.connect(ws_url, open_timeout=15) as ws:
        await ws.send(json.dumps(req))
        raw = await asyncio.wait_for(ws.recv(), timeout=12.0)
        msg = json.loads(raw)
    if "error" in msg:
        return None, 0.0, 0.0, str(msg["error"].get("message", "proposal_erro"))
    prop = msg.get("proposal") or {}
    ask = float(prop.get("ask_price", stake) or stake)
    payout = float(prop.get("payout", 0.0) or 0.0)
    roi = (payout - ask) / ask if ask > 0.0 else 0.0
    return str(prop.get("id", "")), ask, roi, ""


def _business_to_calendar_days(trading_days: int, ref_date: date | None = None) -> int:
    """Converte N pregoes uteis (seg-sex) em dias corridos para duration_unit='d'."""
    start = ref_date or datetime.now(UTC).date()
    cur = start
    counted = 0
    target = max(1, int(trading_days))
    while counted < target:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            counted += 1
    return (cur - start).days


async def _query_proposal_with_fallback(
    ws_url: str,
    symbol: str,
    contract_type: str,
    stake: float,
    duration_days: int,
) -> tuple[str | None, float, float, int, str]:
    """Consulta proposal garantindo N pregoes completos com fallback para feriados."""
    base_days = _business_to_calendar_days(int(duration_days))
    last_err = ""
    for offset in range(3):
        days = base_days + offset
        prop_id, ask, roi, err = await _query_proposal(ws_url, symbol, contract_type, stake, days)
        if prop_id is not None:
            return prop_id, ask, roi, days, ""
        last_err = err
        if "trading day" not in err.lower():
            break
    return None, 0.0, 0.0, base_days, last_err


async def _send_buy(ws_url: str, proposal_id: str, ask_price: float) -> tuple[str | None, str]:
    """Envia ordem buy na sessao autenticada OTP sem expor credenciais."""
    async with websockets.connect(ws_url, open_timeout=15) as ws:
        await ws.send(json.dumps({"buy": proposal_id, "price": round(ask_price, 2)}))
        raw = await asyncio.wait_for(ws.recv(), timeout=12.0)
        msg = json.loads(raw)
    if "error" in msg:
        return None, str(msg["error"].get("message", "buy_erro"))
    buy = msg.get("buy") or {}
    return str(buy.get("contract_id", "")), ""


def _compute_paroli_stake(balance: float, base_pct: float, win_streak: int) -> tuple[float, float]:
    """Calcula stake Paroli 3x respeitando teto absoluto de 5% da banca."""
    mult = min(3.0, 1.0 + 0.5 * max(0, win_streak))
    cap = round(balance * MAX_STAKE_PCT, 2)
    raw = max(1.0, round(balance * base_pct * mult, 2))
    return min(cap, raw), mult


def _compute_binary_stake(
    balance: float,
    base_pct: float,
    win_streak: int,
    sizing_mode: str = "paroli",
) -> tuple[float, float]:
    """Seleciona stake entre Paroli 3x ou 1/4 Kelly fixo respeitando teto de 5%."""
    if sizing_mode == "kelly_quarter":
        cap = round(balance * MAX_STAKE_PCT, 2)
        raw = max(1.0, round(balance * KELLY_QUARTER_PCT, 2))
        return min(cap, raw), 1.0
    return _compute_paroli_stake(balance, base_pct, win_streak)


async def run_binary_d1(
    settings_path: Path,
    *,
    symbols: list[str],
    mode: str = "demo",
    duration_days: int = 3,
    min_zscore: float = 2.0,
    min_payout: float = 0.80,
    base_pct: float = 0.025,
    sizing_mode: str = "paroli",
    require_laya_confirm: bool = False,
    paper_balance: float = 100.0,
    poll_seconds: int = 300,
    once: bool = True,
) -> int:
    """Executa ciclo D1 de Opcoes Binarias em Bolsas Reais via Deriv WSS."""
    logger = logging.getLogger("AETH_BIN")
    _load_dotenv_into_env()
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    laya_cfg = settings.get("laya") if isinstance(settings.get("laya"), dict) else {}
    ind_cfg = {**(laya_cfg.get("indicators") or {}), **H1_INDICATOR_OVERRIDES}
    cycle_settings = {
        **settings,
        "laya": {**laya_cfg, "indicators": ind_cfg},
        "data_handler": {**(settings.get("data_handler") or {}), "micro_granularity": 86400},
    }
    adapter = LayaDecisionAdapter(
        model_id=str(laya_cfg.get("model_id", "convaiinnovations/laya")),
        device=str(laya_cfg.get("device", "auto")),
        context_candles=int(laya_cfg.get("context_candles", 6)),
        revision=laya_cfg.get("model_revision"),
        entry_window_seconds=float(laya_cfg.get("entry_window_seconds", 15.0)),
    )
    await adapter.warmup(settings)

    ws_url = PUBLIC_WS_URL
    balance = paper_balance
    if mode == "demo":
        pat = os.getenv("AETHER_DERIV_PAT", "").strip()
        if not pat:
            raise RuntimeError("AETHER_DERIV_PAT ausente no .env para modo demo")
        session_mgr = DerivPatSession(pat=pat, mode="demo")
        boot = await session_mgr.bootstrap(persist_binding=False)
        ws_url = boot.ws_url
        balance = float(boot.balance)

    traded_epoch: dict[str, int] = {}
    win_streak = 0
    cycle = 0

    try:
        while True:
            cycle += 1
            for sym in symbols:
                pfx = f"[c{cycle}|{sym}]"
                candles = await _load_d1_candles(sym, target=250)
                if len(candles) < 60:
                    logger.info("%s ERRO     | motivo=historico_insuficiente | n=%d", pfx, len(candles))
                    continue
                last_ep = int(candles[-1].epoch)
                if sym in traded_epoch and traded_epoch[sym] == last_ep:
                    logger.info("%s SKIP     | motivo=vela_d1_ja_operada | epoch=%d", pfx, last_ep)
                    continue
                snap = compute_indicators(candles, ind_cfg)
                z20 = compute_zscore_20(candles)
                dec = await adapter.decide(sym, candles, snap.to_dict(), cycle_settings)
                logger.info(
                    "%s PRECO    | c=%.2f | z20=%+.2f | atr=%.2f | rsi14=%.2f",
                    pfx,
                    snap.close,
                    z20,
                    snap.atr_14,
                    snap.rsi_14,
                )
                logger.info(
                    "%s LAYA     | %s | call=%.2f%% | put=%.2f%% | lat=%.2fms",
                    pfx,
                    dec.direction.value,
                    dec.prob_call * 100.0,
                    dec.prob_put * 100.0,
                    dec.latency_ms,
                )
                if abs(z20) < min_zscore:
                    logger.info("%s SKIP     | motivo=zscore_insuficiente | z=%.2f", pfx, z20)
                    continue
                direction = TradeDirection.CALL if z20 < 0.0 else TradeDirection.PUT
                if require_laya_confirm and dec.direction is not direction:
                    logger.info(
                        "%s SKIP     | motivo=laya_divergente | z_dir=%s laya=%s",
                        pfx,
                        direction.value,
                        dec.direction.value,
                    )
                    continue
                stake, mult = _compute_binary_stake(balance, base_pct, win_streak, sizing_mode)
                prop_id, ask, roi, eff_days, err = await _query_proposal_with_fallback(
                    ws_url, sym, direction.value, stake, duration_days
                )
                if prop_id is None:
                    logger.info("%s SKIP     | motivo=proposal_indisponivel | det=%s", pfx, err)
                    continue
                if roi < min_payout:
                    logger.info(
                        "%s SKIP     | motivo=payout_baixo | roi=%.2f%%<%.2f%%",
                        pfx,
                        roi * 100.0,
                        min_payout * 100.0,
                    )
                    continue
                if mode == "demo":
                    cid, buy_err = await _send_buy(ws_url, prop_id, ask)
                    if cid is None:
                        logger.info("%s ERRO     | motivo=falha_buy | det=%s", pfx, buy_err)
                        continue
                else:
                    cid = f"paper-{cycle}-{sym}"
                traded_epoch[sym] = last_ep
                logger.info(
                    "%s ORDEM    | %s | %dd | stake=$%.2f (%.2fx) | sizing=%s | payout=%.2f%% | id=%s",
                    pfx,
                    direction.value,
                    eff_days,
                    ask,
                    mult,
                    sizing_mode,
                    roi * 100.0,
                    cid,
                )
            if once:
                break
            await asyncio.sleep(max(30, int(poll_seconds)))
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("[c-|BIN_D1] STOP     | encerramento_gracioso")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para Opcoes Binarias D1 em Bolsas Reais."""
    handler = logging.StreamHandler()
    handler.setFormatter(_CycleFormatter("%(asctime)s | %(levelname)-4s | %(message)s", datefmt="%H:%M:%S"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Opcoes Binarias D1 em Bolsas Reais via Deriv WSS.")
    parser.add_argument("--settings", default="config/settings.json")
    parser.add_argument("--symbols", default="OTC_NDX,OTC_DJI,OTC_GDAXI,OTC_N225,OTC_FTSE")
    parser.add_argument("--mode", choices=["paper", "demo"], default="demo")
    parser.add_argument("--duration-days", type=int, default=3)
    parser.add_argument("--min-zscore", type=float, default=2.0)
    parser.add_argument("--min-payout", type=float, default=0.80)
    parser.add_argument("--base-pct", type=float, default=0.025)
    parser.add_argument("--sizing-mode", choices=["paroli", "kelly_quarter"], default="paroli")
    parser.add_argument("--require-laya-confirm", action="store_true")
    parser.add_argument("--paper-balance", type=float, default=100.0)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(
        run_binary_d1(
            Path(args.settings),
            symbols=_parse_symbols(args.symbols),
            mode=args.mode,
            duration_days=args.duration_days,
            min_zscore=args.min_zscore,
            min_payout=args.min_payout,
            base_pct=args.base_pct,
            sizing_mode=args.sizing_mode,
            require_laya_confirm=args.require_laya_confirm,
            paper_balance=args.paper_balance,
            poll_seconds=args.poll_seconds,
            once=args.once,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
