"""Inspecao rapida via CLI das metricas Laya System 1 (R_10) e SRE no Prometheus."""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request


def get_metric(metric: str) -> dict[str, str]:
    """Consulta valor instantaneo de uma metrica no Prometheus local."""
    encoded = urllib.parse.quote(metric, safe="")
    url = f"http://localhost:9090/api/v1/query?query={encoded}"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            return {r["metric"].get("symbol", "global"): str(r["value"][1]) for r in data["data"]["result"]}
    except Exception:
        return {}


def main() -> int:
    """Exibe resumo operacional do Laya (R_10) e SLIs SRE do Prometheus."""
    try:
        with urllib.request.urlopen("http://localhost:9090/-/healthy", timeout=3) as resp:
            if getattr(resp, "status", 200) >= 400:
                print("ERRO: Prometheus inacessivel em http://localhost:9090", file=sys.stderr)
                return 1
    except Exception as exc:
        print(f"ERRO: Prometheus inacessivel em http://localhost:9090 ({exc})", file=sys.stderr)
        return 1
    balance = get_metric("last_over_time(aether_session_balance_usd[6h])").get("global", "0")
    profit = get_metric("last_over_time(aether_session_profit_usd[6h])").get("global", "0")
    progress = get_metric("last_over_time(aether_session_progress_pct[6h])").get("global", "0")
    prob = get_metric('last_over_time(aether_inference_prob{symbol="R_10"}[6h])').get("R_10", "0")
    edge = get_metric('last_over_time(aether_inference_payoff_edge{symbol="R_10"}[6h])').get("R_10", "0")
    direction = get_metric('last_over_time(aether_trading_direction{symbol="R_10"}[6h])').get("R_10", "0")
    latency = get_metric("last_over_time(aether_laya_inference_latency_ms[6h])").get("global", "0")
    period = get_metric("last_over_time(aether_laya_signal_period_seconds[6h])").get("global")
    dir_txt = {"1": "CALL", "-1": "PUT"}.get(direction, "FLAT")

    print("=" * 80)
    print("  LAYA SYSTEM 1 (R_10) - RESUMO PROMETHEUS")
    if period is not None:
        print(f"Periodo do ultimo sinal: {period}s")
    print("=" * 80)
    print(f"Banca Sessao: ${balance} | PnL: ${profit} | Stop-Win: {progress}%")
    print(f"Ultima Decisao R_10: dir={dir_txt} | prob={prob} | edge={edge} | lat={latency}ms")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
