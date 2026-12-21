"""Confirmação pareada da política contratual M1 em dias UTC independentes."""

from hashlib import shake_256
from math import fsum, isfinite
from statistics import fmean, quantiles
from typing import Any


Row = dict[str, Any]
_DAY = 86400


def _side(trades: list[Row]) -> Row:
    """Mede apenas desfechos binários na taxa de acerto e na calibração."""
    known = [t for t in trades if type(t.get("win")) is bool]
    errors = [(t["score"] - t["win"]) ** 2 for t in known if t.get("score") is not None]
    wins = sum(t["win"] for t in known)
    return {
        "entries": len(trades),
        "wins": wins,
        "accuracy": wins / len(known) if known else None,
        "brier": fmean(errors) if errors else None,
        "binary": len(known),
    }


def _path(trades: list[Row]) -> Row:
    """Calcula queda monetária desde o pico e perdas consecutivas."""
    high = total = drawdown = 0.0
    streak = worst = 0
    for t in trades:
        total += t["pnl"]
        high = max(high, total)
        drawdown = max(drawdown, high - total)
        streak = streak + 1 if t.get("win") is False else 0
        worst = max(streak, worst)
    return {"drawdown_usd": drawdown, "loss_streak": worst}


def _metrics(rows: list[Row], name: str) -> Row:
    """Conta reembolsos como operações e desfechos pendentes separadamente."""
    trades = [r[name] for r in rows if r[name]["side"]]
    resolved = [t for t in trades if t["pnl"] is not None and t["fixed"] is not None]
    pending = len(trades) - len(resolved)
    stake = fsum(t.get("stake", 0) for t in resolved)
    pnl = fsum(t["pnl"] for t in resolved)
    fixed = fsum(r[name]["fixed"] for r in rows if r[name]["fixed"] is not None)
    missing_fixed = sum(r[name]["fixed"] is None for r in rows)
    metrics = _side(resolved)
    metrics.update(_path(resolved))
    metrics.update(
        entries=len(trades),
        pending=pending,
        missing_fixed=missing_fixed,
        refunds=len(resolved) - metrics["binary"],
        pnl=pnl,
        fixed=fixed,
        per_cycle=pnl / len(rows) if rows else None,
        fixed_per_cycle=fixed / len(rows) if rows else None,
        per_hour=len(trades) * 60 / len(rows) if rows else None,
        per_dollar=pnl / stake if stake and all(t.get("stake") for t in resolved) else None,
        latency=fmean(t.get("latency", 0) for t in trades) if trades else None,
        inversions=sum(t.get("inverted", False) for t in trades),
        by_side={side: _side([t for t in trades if t["side"] == side]) for side in ("CALL", "PUT")},
    )
    return metrics


def _ci(samples: list[float]) -> list[float]:
    """Extrai intervalo percentil bilateral inclusivo."""
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _bootstrap(daily: list[list[Row]], seed: int, replicas: int) -> Row:
    """Sorteia dias UTC inteiros e preserva pares, SKIPs e tamanhos dos dias."""
    days = len(daily)
    stream = shake_256(str(seed).encode())
    size = replicas * days
    while True:
        indices = [n % days for n in stream.digest(size) if n < 256 - 256 % days]
        if len(indices) >= replicas * days:
            break
        size *= 2
    counts = list(map(len, daily))
    draws = [indices[i : i + days] for i in range(0, replicas * days, days)]
    result = {}
    for field in ("fixed", "pnl"):
        ref = [fsum(row["reference"][field] for row in day) for day in daily]
        cand = [fsum(row["candidate"][field] for row in day) for day in daily]
        gains = []
        deltas = []
        for draw in draws:
            size = sum(counts[i] for i in draw)
            gains.append(fsum(cand[i] for i in draw) / size)
            deltas.append(fsum(cand[i] - ref[i] for i in draw) / size)
        result[field] = _ci(gains)
        result[field + "_delta"] = _ci(deltas)
    return result


def _window(rows: list[Row], start: int, cfg: Row) -> Row:
    """Aplica critérios de frequência e retorno a uma janela independente."""
    days = int(cfg.get("days", 28))
    end = start + days * _DAY
    daily: list[list[Row]] = [[] for _ in range(days)]
    items = [r for r in rows if start <= r["epoch"] < end]
    hours = [0] * 24
    for r in items:
        daily[(r["epoch"] - start) // _DAY].append(r)
        hours[r["epoch"] // 3600 % 24] += 1
    ref = _metrics(items, "reference")
    cand = _metrics(items, "candidate")
    result: Row = {
        "start": start,
        "end": end,
        "status": "inconclusivo",
        "coverage": len(items) / (days * 1440),
        "reference": ref,
        "candidate": cand,
        "intervals": {},
        "observed_per_day": list(map(len, daily)),
        "observed_per_hour": hours,
    }
    if not all(daily) or result["coverage"] < cfg.get("min_coverage", 0.90):
        return result
    if any(m["pending"] or m["missing_fixed"] for m in (ref, cand)):
        return result
    if items[-1]["epoch"] < end - 60 or not ref["binary"]:
        return result
    intervals = _bootstrap(daily, cfg.get("seed", 1729), cfg.get("replicas", 2000))
    result["intervals"] = intervals
    passed = (
        cand["entries"] >= cfg.get("min_frequency", 0.9) * ref["entries"]
        and cand["binary"]
        and cand["accuracy"] > ref["accuracy"]
        and all(bounds[0] > 0 for bounds in intervals.values())
    )
    result["status"] = "aprovado_demo_controlada" if passed else "reprovado"
    return result


def report(rows: list[Row], start: int, config: Row) -> Row:
    """Decide a confirmação sem promover, agendar ou executar compras."""
    if not 1 <= config.get("days", 28) <= 256 or config.get("gap_days", 1) < 1:
        raise ValueError("Intervalo incompatível com a confirmação M1")
    epochs = [r["epoch"] for r in rows]
    if start % _DAY or epochs != sorted(set(epochs)) or any(t % 60 for t in epochs):
        raise ValueError("Fronteiras M1 fora de ordem, duplicadas ou desalinhadas")
    for row in rows:
        for t in (row["reference"], row["candidate"]):
            if any(v is not None and not isfinite(v) for v in (t["pnl"], t["fixed"])):
                raise ValueError("Resultado inválido")
    length = config.get("days", 28) * _DAY
    second = start + length + config.get("gap_days", 1) * _DAY
    windows = [_window(rows, t, config) for t in (start, second)]
    overlap = any(
        t.get("settled_at", 0) >= second
        for row in rows
        if start <= row["epoch"] < start + length
        for t in (row["reference"], row["candidate"])
    )
    statuses = {w["status"] for w in windows}
    if overlap or "inconclusivo" in statuses:
        status = "inconclusivo"
    elif "reprovado" in statuses:
        status = "reprovado"
    else:
        status = "aprovado_demo_controlada"
    support = config.get("formal_support") is True
    approved = status == "aprovado_demo_controlada"
    return {
        "simulation_status": status,
        "formal_support": support,
        "status": "inconclusivo" if approved and not support else status,
        "windows": windows,
        "overlap": overlap,
        "automatic_promotion": False,
    }


def audit_contracts(rows: list[Row]) -> Row:
    """Compara simulações e contratos conciliados sem misturar a coleta demo-live com o estudo."""
    by_delay: dict[str, list[bool]] = {}
    bins: dict[str, list[int]] = {}
    seen: set[int] = set()
    unresolved = 0
    for row in rows:
        cid = row["contract_id"]
        if cid in seen:
            continue
        seen.add(cid)
        delay = row["entry_time"] - (row["signal_epoch"] + 60)
        side = row["side"]
        if type(row["win"]) is not bool or type(row["simulated_win"]) is not bool or delay < 0:
            unresolved += 1
            continue
        key = f"{side}:{delay // 5 * 5}-{delay // 5 * 5 + 4}"
        by_delay.setdefault(key, []).append(row["win"] == row["simulated_win"])
        if row.get("study_id") and row["study_id"] != "demo-live":
            low = min(19, int(row["score"] * 20)) / 20
            bins.setdefault(f"{row['study_id']}:{side}:{low:.2f}", []).append(row["entry_time"] // _DAY)
    return {
        "unresolved": unresolved,
        "by_delay": {k: {"n": len(v), "agreement": fmean(v)} for k, v in by_delay.items()},
        "supported_bins": sorted(k for k, v in bins.items() if len(v) >= 200 and len(set(v)) >= 14),
    }
