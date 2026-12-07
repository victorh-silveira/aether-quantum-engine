"""Compara previsões congeladas do Laya, com e sem os três vetos de exaustão."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from tools.laya_paired_statistics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, DaySamples, Trades, paired
from tools.laya_skip_replay import load_candles


VARIANTS = ("anterior", "v4", "curta")
POLICIES = ("base", "com_vetos")
PERIOD = 300
WINDOW = 250
SIMULATED_NET_PAYOUT = 0.78
MIN_NET_PAYOUT = 0.75


@dataclass(frozen=True)
class Signal:
    """Decisão de uma variante no mesmo fechamento causal."""

    direction: str
    score: float
    skip_base: bool
    skip_full: bool


@dataclass(frozen=True)
class Contract:
    """Dados econômicos e classificação pelos ticks do contrato conciliado."""

    price: float
    gross: float
    profit: float
    win: bool


def side(direction: str) -> str:
    """Exige o contrato Rise/Fall explicitamente identificado."""
    if direction not in ("CALL", "PUT"):
        raise ValueError(f"Direção inválida: {direction!r}")
    return direction


def boundary(epoch: int) -> int:
    """Exige um instante de decisão na grade M5 UTC."""
    if type(epoch) is not int or epoch < 0 or epoch % PERIOD:
        raise ValueError(f"Epoch fora da grade M5: {epoch!r}")
    return epoch


def outcomes(path: Path, start: int, end: int) -> dict[int, float]:
    """Obtém movimento close(t) para close(t+1) após 250 velas fechadas contíguas."""
    boundary(start)
    boundary(end)
    if end <= start:
        raise ValueError("Janela cronológica vazia")
    candles = load_candles(path)
    labels = {}
    for i in range(WINDOW, len(candles)):
        target = candles[i]
        if start <= target.epoch < end and target.epoch - candles[i - WINDOW].epoch == WINDOW * PERIOD:
            labels[target.epoch] = target.close - candles[i - 1].close
    if not labels:
        raise ValueError("Sem ciclos elegíveis com 250 velas fechadas")
    return labels


def read_signals(path: Path, labels: dict[int, float]) -> dict[str, list[Signal]]:
    """Recusa resultados parciais, duplicatas e sinais sem vela-alvo independente."""
    signals = {name: {} for name in VARIANTS}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            epoch = boundary(row["epoch"])
            name = row["variant"]
            if name not in signals or epoch not in labels or epoch in signals[name]:
                raise ValueError(f"Par epoch/variante inesperado ou duplicado: {epoch}/{name}")
            a, b = row["skip_base"], row["skip_full"]
            if type(a) is not bool or type(b) is not bool or (a and not b):
                raise ValueError(f"Vetos incompatíveis em {epoch}/{name}")
            score = row["probability"]
            if type(score) not in (int, float) or not 0.5 <= score <= 1.0:
                raise ValueError(f"Score da direção fora de [0.5, 1]: {score!r}")
            signals[name][epoch] = Signal(side(row["direction"]), score, a, b)
    ordered = {}
    for name, series in signals.items():
        if series.keys() != labels.keys():
            raise ValueError(f"Ciclos incompletos para {name}: {len(series)}/{len(labels)}")
        ordered[name] = [series[e] for e in labels]
    return ordered


def read_contracts(path: Path, start: int, end: int) -> dict[tuple[int, str], Contract]:
    """Valida compras liquidadas e rejeita ambiguidade entre trades do mesmo lado/ciclo."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("A entrada de contratos deve ser uma lista JSON")
    contracts = {}
    for row in payload:
        epoch = boundary(row["epoch"])
        if not start <= epoch < end:
            continue
        direction = side(row["direction"])
        key = (epoch, direction)
        if key in contracts:
            raise ValueError(f"Mais de um contrato conciliado para {key}")
        values = [float(row[k]) for k in ("buy_price", "payout", "profit", "entry_tick", "exit_tick")]
        price, gross, profit, entry, exit_tick = values
        if not all(map(math.isfinite, values)) or min(price, gross, entry, exit_tick) <= 0.0:
            raise ValueError(f"Contrato inválido para {key}")
        win = exit_tick > entry if direction == "CALL" else exit_tick < entry
        expected = gross - price if win else -price
        if not math.isclose(profit, expected, abs_tol=0.011, rel_tol=0):
            raise ValueError(f"Liquidação e ticks divergentes para {key}")
        contracts[key] = Contract(price, gross, profit, win)
    return contracts


def evidence(signals: list[Signal], labels: dict, contracts: dict) -> dict[str, Trades]:
    """Constrói observações de fechamento ou de broker sobre a mesma grade de decisão."""
    scores = np.asarray([s.score for s in signals])
    signed_move = np.asarray(
        [move if s.direction == "CALL" else -move for move, s in zip(labels.values(), signals, strict=True)]
    )
    wins = signed_move > 0
    ones = np.ones(len(signals))
    sim = Trades(
        np.ones(len(signals), dtype=bool),
        scores * (1 + SIMULATED_NET_PAYOUT) > 1,
        wins,
        scores,
        ones,
        np.where(wins, SIMULATED_NET_PAYOUT, -1),
    )
    matched = [contracts.get((e, s.direction)) for e, s in zip(labels, signals, strict=True)]
    observed = np.asarray([c is not None for c in matched])
    prices = np.asarray([c.price if c else 1.0 for c in matched])
    gross = np.asarray([c.gross if c else 0.0 for c in matched])
    selected = observed & (gross / prices >= 1 + MIN_NET_PAYOUT) & (scores * gross / prices > 1)
    real = Trades(
        observed,
        selected,
        np.asarray([bool(c and c.win) for c in matched]),
        scores,
        prices,
        np.asarray([c.profit if c else 0.0 for c in matched]),
    )
    return {"simulacao_m5": sim, "contratos_conciliados": real}


def summarize(signals: list[Signal], labels: dict, contracts: dict, days: DaySamples) -> tuple[dict, dict]:
    """Avalia cada política e isola o efeito incremental dos três vetos."""
    policy_masks = {
        "base": np.asarray([not s.skip_base for s in signals]),
        "com_vetos": np.asarray([not s.skip_full for s in signals]),
    }
    results, portfolios = {}, {}
    for source, market in evidence(signals, labels, contracts).items():
        by_policy = {}
        portfolios[source] = {}
        for name, mask in policy_masks.items():
            portfolio = replace(market, chosen=mask & market.chosen)
            portfolios[source][name] = portfolio
            totals, _ = portfolio.evaluate(days, market.observed)
            totals["elegiveis_antes_da_cotacao"] = int(mask.sum())
            totals["sem_cotacao_comprovada"] = (
                int((mask & ~market.observed).sum()) if source == "contratos_conciliados" else None
            )
            totals["rejeitados_payout_ou_edge"] = int((mask & market.observed & ~market.chosen).sum())
            totals["calibracao_das_apostas"] = market.calibration(days, portfolio.chosen)
            by_policy[name] = totals
        base, full = portfolios[source]["base"], portfolios[source]["com_vetos"]
        removed = replace(market, chosen=base.chosen & ~full.chosen)
        measured, _ = removed.evaluate(days, market.observed)
        results[source] = {
            "politicas": by_policy,
            "calibracao_todas_decisoes_observaveis": market.calibration(days, market.observed),
            "retirados_pelos_tres_vetos": {
                k: measured[k] for k in ("wins", "losses", "pnl_unidades", "pnl_nas_stakes_de_origem")
            },
            "efeito_incremental_dos_vetos": paired(base, full, days),
        }
    return results, portfolios


def digest(path: Path) -> str:
    """Identifica o conteúdo exato de cada entrada auditada."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report(predictions: Path, candles: Path, contracts: Path, start: int, end: int) -> dict:
    """Gera um relatório final apenas após a reconciliação de todos os ciclos elegíveis."""
    labels = outcomes(candles, start, end)
    signals = read_signals(predictions, labels)
    observed = read_contracts(contracts, start, end)
    days = DaySamples.build(list(labels), start, end)
    results, portfolios = {}, {}
    for name, rows in signals.items():
        results[name], portfolios[name] = summarize(rows, labels, observed, days)
    comparisons = {}
    for first, second in combinations(VARIANTS, 2):
        comparisons[f"{second}_menos_{first}"] = {
            source: {
                policy: paired(portfolios[first][source][policy], portfolios[second][source][policy], days)
                for policy in POLICIES
            }
            for source in portfolios[first]
        }
    return {
        "janela_decisao_utc": {"inicio_inclusivo": start, "fim_exclusivo": end},
        "ciclos_na_grade": (end - start) // PERIOD,
        "ciclos_elegiveis": len(labels),
        "contratos_na_janela": len(observed),
        "entradas_sha256": {
            k: digest(p) for k, p in (("predictions", predictions), ("candles", candles), ("contracts", contracts))
        },
        "protocolo": {
            "simulacao": "Stake unitária; fechamento ao fechamento seguinte; empate perde; edge estritamente positivo.",
            "payout_simulado_liquido": SIMULATED_NET_PAYOUT,
            "payout_minimo_liquido_observado": MIN_NET_PAYOUT,
            "contratos": "Somente epoch e lado coincidentes com compra liquidada e seus ticks. A ausência de compra deixa a cotação desconhecida.",
            "retorno": "Unidades somam o lucro líquido de cada trade dividido por sua stake. O retorno sobre capital pondera pelas stakes de origem.",
            "drawdown": "Máxima queda do P&L acumulado em unidades, desde um pico incluindo zero. No broker, condicional à cobertura.",
            "comparacoes": "Mesmos ciclos observáveis por par. O retorno por ciclo do broker usa somente esta cobertura.",
            "ic95": "Percentis 2,5 e 97,5 por reamostragem pareada de dias UTC inteiros com reposição, preservando ordem intradia. Null se faltar suporte ou houver denominador zero nas réplicas.",
            "dias_utc": days.order.shape[1],
            "replicas": BOOTSTRAP_SAMPLES,
            "semente": BOOTSTRAP_SEED,
        },
        "variantes": results,
        "comparacoes_pareadas": comparisons,
    }


def main() -> None:
    """Recebe os arquivos do replay e grava um relatório JSON em UTF-8."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "candles", "contracts", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    args = parser.parse_args()
    result = report(args.predictions, args.candles, args.contracts, args.start, args.end)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
