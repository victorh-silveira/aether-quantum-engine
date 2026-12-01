"""Compara filtros de SKIP em velas M5, sem acessar o executor de ordens."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from scipy.stats import binomtest

from src.domain.indicators.technical_indicators import IndicatorSnapshot, compute_indicators
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.services.laya_bollinger_policy import bollinger_consensus
from src.domain.services.laya_skip_policy import evaluate_laya_skip
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter
from src.shared.settings_io import load_settings_json


PERIOD = 300
WINDOW = 120
PAYOUTS = (0.75, 0.78)
MIN_RETENTION = 0.50
MIN_SAMPLES = 60
BASELINE = {"enabled": False}
MINORITY_THRESHOLDS_PP = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
MIN_MINORITY_CHANGES = 5


@dataclass(frozen=True, slots=True)
class Observation:
    """Decisão causal e movimento observado na vela seguinte."""

    snapshot: IndicatorSnapshot
    decision: LayaDecision
    outcome: str


def load_candles(path: Path) -> list[Candle]:
    """Carrega o parquet M5 e trata registros incompletos como lacunas."""
    rows = (
        pl.read_parquet(path)
        .filter((pl.col("symbol") == "R_10") & (pl.col("granularity") == PERIOD))
        .select("epoch", "open", "high", "low", "close")
        .drop_nulls()
        .sort("epoch")
    )
    candles = []
    seen = set()
    for epoch, opening, high, low, close in rows.iter_rows():
        if epoch in seen:
            raise ValueError(f"Epoch duplicado: {epoch}")
        seen.add(epoch)
        if epoch % PERIOD or not all(math.isfinite(value) and value > 0 for value in (opening, high, low, close)):
            continue
        if not low <= min(opening, close) <= max(opening, close) <= high:
            continue
        candles.append(Candle("R_10", opening, high, low, close, datetime.fromtimestamp(epoch, tz=UTC), epoch))
    return candles


def windows(candles: list[Candle], start: int, end: int):
    """Produz janelas causais contíguas com observação e alvo na mesma partição."""
    for index in range(WINDOW - 1, len(candles) - 1):
        current, future = candles[index : index + 2]
        if current.epoch + PERIOD < start or future.epoch + PERIOD >= end:
            continue
        first = candles[index - WINDOW + 1]
        if future.epoch - first.epoch != WINDOW * PERIOD:
            continue
        yield candles[index - WINDOW + 1 : index + 1], future.close


async def infer(adapter: LayaDecisionAdapter, config: dict, pairs: list) -> list[Observation]:
    """Calcula cada decisão uma vez com o mesmo adaptador do ciclo operacional."""
    results = []
    for bars, next_close in pairs:
        snapshot = compute_indicators(bars)
        decision = await adapter.decide("R_10", bars, snapshot.to_dict(), config)
        close = bars[-1].close
        outcome = "CALL" if next_close > close else "PUT" if next_close < close else "EMPATE"
        results.append(Observation(snapshot, decision, outcome))
    return results


def candidates() -> list[dict]:
    """Enumera filtros individuais com valores fixados antes do replay."""
    grid = {
        "min_probability": (0.55, 0.57, 0.59, 0.61),
        "min_body_atr": (0.10, 0.15, 0.20, 0.25),
        "block_counter_momentum": (True,),
        "block_strong_counter_trend": (True,),
    }
    return [{"enabled": True, key: value} for key, values in grid.items() for value in values]


def score(
    observations: list[Observation],
    policy: dict,
    *,
    threshold: float | None = None,
    allow_minority: bool = True,
    edge_at_payout: float | None = None,
    veto_lower_inversion: bool = False,
) -> dict:
    """Mede retenção e resultado simulado, com empate contabilizado como perda."""
    config = {"laya": {"skip_policy": policy}}
    wins = losses = 0
    streak = longest_loss_streak = 0
    reasons: dict[str, Counter] = {}
    inversions: dict[str, Counter] = {}
    for entry in observations:
        decision = entry.decision
        if threshold is not None:
            decision, reason = bollinger_consensus(
                decision,
                entry.snapshot.bollinger_pct_b,
                threshold,
                allow_minority=allow_minority,
                veto_lower_inversion=veto_lower_inversion,
            )
            if decision is None:
                vetoed_side = "CALL" if reason == "minoria_inferior_vetada" else entry.decision.direction.name
                hit = vetoed_side == entry.outcome
                reasons.setdefault(reason, Counter())[("acertos_vetados" if hit else "erros_evitados")] += 1
                continue
        hit = decision.direction.name == entry.outcome
        verdict = evaluate_laya_skip(decision, entry.snapshot, config)
        negative_edge = edge_at_payout is not None and decision.probability * (1 + edge_at_payout) < 1
        if verdict.should_skip or negative_edge:
            reason = verdict.reason.split("(", 1)[0] if verdict.should_skip else "edge_negativo"
            reasons.setdefault(reason, Counter())[("acertos_vetados" if hit else "erros_evitados")] += 1
        else:
            wins += hit
            losses += not hit
            streak = 0 if hit else streak + 1
            longest_loss_streak = max(longest_loss_streak, streak)
            if decision.direction != entry.decision.direction:
                route = f"{entry.decision.direction.name}->{decision.direction.name}"
                inversions.setdefault(route, Counter())["wins" if hit else "losses"] += 1
    total = len(observations)
    accepted = wins + losses
    return {
        "politica": policy,
        "ciclos": total,
        "aceitos": accepted,
        "wins": wins,
        "losses": losses,
        "skips": total - accepted,
        "maior_sequencia_losses": longest_loss_streak,
        "inversoes": {route: dict(counts) for route, counts in inversions.items()},
        "empates": sum(entry.outcome == "EMPATE" for entry in observations),
        "retencao": accepted / total,
        "vetos": {reason: dict(counts) for reason, counts in reasons.items()},
        "retorno_por_stake": {rate: (wins * rate - losses) / accepted if accepted else None for rate in PAYOUTS},
        "retorno_por_ciclo": {rate: (wins * rate - losses) / total for rate in PAYOUTS},
    }


def compare_directions(observations: list[Observation], policy: dict) -> dict:
    """Compara os dois lados no mesmo período com e sem os filtros configurados."""
    inverted = [replace(entry, decision=entry.decision.inverted()) for entry in observations]
    return {
        "original": {"todos": score(observations, BASELINE), "com_filtros": score(observations, policy)},
        "invertido": {"todos": score(inverted, BASELINE), "com_filtros": score(inverted, policy)},
    }


def minority_score(observations: list[Observation], threshold_pp: float) -> dict:
    """Mede o efeito pareado de inverter a partir da margem em velas sem empate."""
    original_hits = restored = lost = 0
    for entry in observations:
        if entry.outcome == "EMPATE":
            continue
        hit = entry.decision.direction.name == entry.outcome
        original_hits += hit
        if entry.decision.with_minority_margin(threshold_pp).direction is not entry.decision.direction:
            restored += not hit
            lost += hit
    changes = restored + lost
    return {
        "limiar_pp": threshold_pp,
        "ciclos": len(observations),
        "acertos_originais": original_hits,
        "acertos_regra_minoria": original_hits + restored - lost,
        "erros_corrigidos": restored,
        "acertos_perdidos": lost,
        "inversoes_com_alvo_binario": changes,
        "p_valor_unilateral": float(binomtest(restored, changes, 0.5, alternative="greater").pvalue)
        if changes
        else None,
    }


async def compare_minority(adapter, config: dict, selection: list, test: list) -> dict:
    """Escolhe X na seleção e abre o teste apenas para o limiar escolhido."""
    observations = await infer(adapter, config, selection)
    scores = [minority_score(observations, threshold) for threshold in MINORITY_THRESHOLDS_PP]
    eligible = [row for row in scores if row["inversoes_com_alvo_binario"] >= MIN_MINORITY_CHANGES]
    candidate = max(eligible, key=lambda row: (row["acertos_regra_minoria"], row["limiar_pp"]), default=None)
    if candidate is None or candidate["acertos_regra_minoria"] <= candidate["acertos_originais"]:
        return {"grade": scores, "motivo": "sem_ganho_na_selecao"}
    measured = minority_score(await infer(adapter, config, test), candidate["limiar_pp"])
    p_value = measured["p_valor_unilateral"]
    validated = (
        measured["inversoes_com_alvo_binario"] >= MIN_MINORITY_CHANGES and p_value is not None and p_value < 0.05
    )
    return {"grade": scores, "candidato": candidate, "teste": measured, "validado": validated}


def passes(candidate: dict, baseline: dict) -> bool:
    """Exige retenção mínima, retorno positivo e ganho sobre a referência."""
    return candidate["retencao"] >= MIN_RETENTION and all(
        candidate["retorno_por_ciclo"][rate] > max(0.0, baseline["retorno_por_ciclo"][rate]) for rate in PAYOUTS
    )


def checkpoint_cutoff(config: dict, manifest_path: Path) -> int:
    """Vincula o corte temporal ao manifesto efetivamente usado pelo checkpoint."""
    checkpoint = Path(config["laya"]["approved_checkpoint"])
    approval = json.loads((checkpoint / "approval.json").read_text(encoding="utf-8"))
    raw_manifest = manifest_path.read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != approval["dataset_sha256"]:
        raise ValueError("Manifesto não corresponde ao dataset do checkpoint ativo")
    return int(json.loads(raw_manifest)["cutoff"])


async def compare_bollinger(adapter, config: dict, selection: list, test: list) -> dict:
    """Seleciona X cronologicamente e mede apenas o candidato congelado no teste."""
    policy = config["laya"].get("skip_policy", {})
    calibration = await infer(adapter, config, selection)
    baseline = score(calibration, policy)

    def accepted(candidate: dict, reference: dict) -> bool:
        return (
            candidate["aceitos"] >= MIN_SAMPLES
            and candidate["aceitos"] >= reference["aceitos"] * MIN_RETENTION
            and all(candidate["retorno_por_ciclo"][rate] > reference["retorno_por_ciclo"][rate] for rate in PAYOUTS)
        )

    grid = {limit: score(calibration, policy, threshold=limit) for limit in (0.05, 0.10, 0.15)}
    eligible = [limit for limit, row in grid.items() if accepted(row, baseline)]
    report = {"selecao": {"referencia": baseline, "grade": grid}, "aprovada": False}
    if not eligible:
        return {**report, "motivo": "nenhuma_candidata_passou_na_selecao"}
    limit = max(eligible, key=lambda value: (grid[value]["retorno_por_ciclo"][0.75], -value))
    observations = await infer(adapter, config, test)
    reference = score(observations, policy)
    candidate = score(observations, policy, threshold=limit)
    return {
        **report,
        "x": limit,
        "teste": {
            "referencia": reference,
            "maioria": score(observations, BASELINE),
            "sem_inversao": score(observations, policy, threshold=limit, allow_minority=False),
            "candidata": candidate,
            "com_edge": {rate: score(observations, policy, threshold=limit, edge_at_payout=rate) for rate in PAYOUTS},
        },
        "aprovada": accepted(candidate, reference),
    }


async def run(args: argparse.Namespace) -> dict:
    """Seleciona uma política antes de inferir o período independente."""
    config = load_settings_json()
    candles = load_candles(args.parquet)
    end = min(args.test_end, int(time.time()))
    selection = list(windows(candles, args.selection_start, args.test_start))
    test = list(windows(candles, args.test_start, end))
    if manifest := getattr(args, "bollinger_manifest", None):
        cutoff = checkpoint_cutoff(config, manifest)
        selection = [pair for pair in selection if pair[0][0].epoch >= cutoff]
        test = [pair for pair in test if pair[0][0].epoch >= cutoff]
    report = {
        "modelo": config["laya"]["model_id"],
        "checkpoint": config["laya"].get("approved_checkpoint"),
        "periodos_utc_epoch": {"selecao": [args.selection_start, args.test_start], "teste": [args.test_start, end]},
        "amostras": {"selecao": len(selection), "teste": len(test)},
        "alvo": "Fechamento M5 seguinte, aproximação do contrato. Empate conta como perda.",
        "cotacao": "Payout fixo por cenário, sem cotação histórica ou atraso de execução.",
        "kelly": config["risk_management"]["kelly"],
        "aprovada": False,
    }
    if len(selection) < MIN_SAMPLES or len(test) < MIN_SAMPLES:
        return {**report, "motivo": f"amostra_insuficiente: mínimo de {MIN_SAMPLES} ciclos por período"}
    laya = config["laya"]
    adapter = LayaDecisionAdapter(
        model_id=laya["model_id"],
        device=laya.get("device", "auto"),
        context_candles=int(laya.get("context_candles", 6)),
        approved_checkpoint=laya.get("approved_checkpoint", ""),
    )
    if getattr(args, "minority", False):
        report.pop("aprovada")
        report["minoria"] = await compare_minority(adapter, config, selection, test)
        return report
    if manifest:
        return {**report, **await compare_bollinger(adapter, config, selection, test), "corte_dataset": cutoff}
    observations = await infer(adapter, config, selection)
    baseline = score(observations, BASELINE)
    results = [score(observations, policy) for policy in candidates()]
    report["selecao"] = {
        "referencia": baseline,
        "candidatas": results,
        "comparacao_direcional": compare_directions(observations, laya.get("skip_policy", {})),
    }
    eligible = [result for result in results if passes(result, baseline)]
    if not eligible:
        return {**report, "motivo": "nenhuma_candidata_passou_na_selecao"}
    best = max(eligible, key=lambda result: (result["retorno_por_ciclo"][PAYOUTS[0]], result["retencao"]))
    observations = await infer(adapter, config, test)
    reference = score(observations, BASELINE)
    candidate = score(observations, best["politica"])
    report.update(
        teste={
            "referencia": reference,
            "candidata": candidate,
            "comparacao_direcional": compare_directions(observations, laya.get("skip_policy", {})),
        },
        aprovada=passes(candidate, reference),
        criterios={
            "retencao": candidate["retencao"] >= MIN_RETENTION,
            "retorno_positivo": {rate: candidate["retorno_por_ciclo"][rate] > 0 for rate in PAYOUTS},
            "melhora_vs_referencia": {
                rate: candidate["retorno_por_ciclo"][rate] > reference["retorno_por_ciclo"][rate] for rate in PAYOUTS
            },
        },
    )
    return report


def main() -> None:
    """Executa o replay e emite JSON sem modificar os settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--selection-start", required=True, type=int, help="Início da seleção em epoch UTC")
    parser.add_argument("--test-start", required=True, type=int, help="Início do período independente em epoch UTC")
    parser.add_argument("--test-end", required=True, type=int, help="Fim exclusivo do teste em epoch UTC")
    parser.add_argument("--minority", action="store_true", help="Testa a inversão por margem em ordem cronológica.")
    parser.add_argument("--bollinger-manifest", type=Path, help="Manifesto do dataset do checkpoint para o replay BB")
    args = parser.parse_args()
    if not 0 < args.selection_start < args.test_start < args.test_end:
        parser.error("Informe os três cortes cronológicos em ordem crescente.")
    print(json.dumps(asyncio.run(run(args)), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
