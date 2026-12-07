"""Inspecao rapida via CLI das metricas Laya System 1 (R_10 M5) e SRE no Prometheus."""

from __future__ import annotations

import json
import urllib.request


def get_metric(metric: str) -> dict[str, str]:
    """Consulta valor instantaneo de uma metrica no Prometheus local."""
    url = f"http://localhost:9090/api/v1/query?query={metric}"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            return {r["metric"].get("symbol", "global"): str(r["value"][1]) for r in data["data"]["result"]}
    except Exception:
        return {}


def main() -> int:
    """Exibe resumo operacional do Laya (R_10 M5) e SLIs SRE do Prometheus."""
    balance = get_metric("last_over_time(aether_session_balance_usd[6h])").get("global", "0")
    profit = get_metric("last_over_time(aether_session_profit_usd[6h])").get("global", "0")
    progress = get_metric("last_over_time(aether_session_progress_pct[6h])").get("global", "0")
    prob = get_metric("last_over_time(aether_inference_prob%7Bsymbol=%22R_10%22%7D[6h])").get("R_10", "0")
    edge = get_metric("last_over_time(aether_inference_payoff_edge%7Bsymbol=%22R_10%22%7D[6h])").get("R_10", "0")
    direction = get_metric("last_over_time(aether_trading_direction%7Bsymbol=%22R_10%22%7D[6h])").get("R_10", "0")
    latency = get_metric("last_over_time(aether_laya_inference_latency_ms[6h])").get("global", "0")
    dir_txt = {"1": "CALL", "-1": "PUT"}.get(direction, "FLAT")

    print("=" * 80)
    print("  LAYA SYSTEM 1 (R_10 M5) - RESUMO PROMETHEUS")
    print("=" * 80)
    print(f"Banca Sessao: ${balance} | PnL: ${profit} | Stop-Win: {progress}%")
    print(f"Ultima Decisao R_10: dir={dir_txt} | prob={prob} | edge={edge} | lat={latency}ms")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
