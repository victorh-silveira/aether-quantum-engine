"""Agrega sinais em sombra com proxy de ticks, cobertura e diferenças pareadas."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.laya_paired_statistics import DaySamples, Trades, paired
from tools.laya_shadow import PERIOD, VARIANTS


COHORT = "primeira_vela_contra_tendencia_forte"
CROSSOVER = "primeira_vela_contra_tendencia_forte_cruzou_corte"


def score(signals, quotes, outcomes, chosen_cohort, manifest, *, skip_key="skip_full"):
    """Constrói exposições sem imputar resultado aos ciclos sem observação."""
    observed, selected, wins, scores, returns = [], [], [], [], []
    for signal, quote, outcome, cohort in zip(signals, quotes, outcomes, chosen_cohort, strict=True):
        known = bool(signal and quote.get("status") == "ok" and outcome.get("status") == "proxy_ticks" and cohort)
        observed.append(known)
        wins.append(bool(known and outcome["win"]))
        probability = signal["probability"] if signal else 0.5
        scores.append(probability)
        rate = quote["payout"] / quote["ask"] - 1 if known else 0.0
        returns.append(rate if wins[-1] else -1.0)
        selected.append(
            bool(
                known
                and signal["decisao_na_janela"]
                and not signal[skip_key]
                and rate >= manifest["min_payout"]
                and probability > quote["break_even"]
                and quote["adverse_atr"] <= manifest["slippage_atr"]
            )
        )
    return Trades(*(np.asarray(values) for values in (observed, selected, wins, scores, np.ones(len(scores)), returns)))


def summarize(path: Path) -> dict:
    """Relaciona cada cotação e resultado ao mesmo ciclo e lado em ambas as variantes."""
    with path.open(encoding="utf-8") as stream:
        manifest = json.loads(next(stream))
        if manifest["mode"] != "demo_shadow":
            raise ValueError("Manifesto de sombra demo obrigatório")
        cycles, outcomes = {}, {}
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["event"] == "cycle":
                records, key = cycles, row["epoch"]
            elif row["event"] == "outcome":
                records, key = outcomes, (row["epoch"], row["direction"])
            else:
                raise ValueError("Evento de sombra desconhecido")
            if key in records:
                raise ValueError(f"Evento duplicado: {key}")
            records[key] = row
    if not cycles:
        raise ValueError("A coleta ainda não registrou ciclos")
    epochs = list(range(min(cycles), max(cycles) + PERIOD, PERIOD))
    days = DaySamples.build(epochs, epochs[0], epochs[-1] + PERIOD)
    variants, portfolios = {}, {}
    for variant in manifest.get("variants", VARIANTS):
        signals, matches, settled, cohort = [], [], [], []
        for epoch in epochs:
            cycle = cycles.get(epoch, {})
            signal = next((s for s in cycle.get("signals", []) if s["variant"] == variant), None)
            quote, outcome = {}, {}
            if signal:
                direction = signal["direction"]
                quote = dict(cycle["quotes"][direction])
                outcome = outcomes.get((epoch, direction), {})
                if quote["status"] == "ok":
                    feature = cycle["features"]
                    sign = 1 if direction == "CALL" else -1
                    quote["adverse_atr"] = (
                        (quote["spot"] - feature["close"]) * sign / feature["atr"] if feature["atr"] > 0 else 0.0
                    )
            signals.append(signal)
            matches.append(quote)
            settled.append(outcome)
            cohort.append(bool(signal and signal[COHORT]))
        cutoff = manifest["policy"]["min_probability"]
        crossover = [False] + [
            bool(
                included
                and previous
                and current
                and previous["direction"] == current["direction"]
                and previous["probability"] < cutoff <= current["probability"]
            )
            for previous, current, included in zip(signals[:-1], signals[1:], cohort[1:], strict=True)
        ]
        variants[variant], portfolios[variant] = {}, {}
        for label, mask in (("geral", [True] * len(epochs)), (COHORT, cohort), (CROSSOVER, crossover)):
            trades = score(signals, matches, settled, mask, manifest)
            portfolios[variant][label] = trades
            summary, _ = trades.evaluate(days, trades.observed)
            summary["sinais"] = sum(
                signal is not None and included for signal, included in zip(signals, mask, strict=True)
            )
            summary["cotacoes_validas"] = sum(
                quote.get("status") == "ok" and included for quote, included in zip(matches, mask, strict=True)
            )
            summary["calibracao"] = trades.calibration(days, trades.observed)
            summary["acertos_dos_skips_observados"] = int(
                np.count_nonzero(trades.observed & ~trades.chosen & trades.win)
            )
            summary["erros_dos_skips_observados"] = int(
                np.count_nonzero(trades.observed & ~trades.chosen & ~trades.win)
            )
            variants[variant][label] = summary
        baseline = portfolios[variant]["geral"]
        compared = [signal is not None and "skip_sem_keltner" in signal for signal in signals]
        if manifest.get("experiment") == "keltner_isolado" or any(compared):
            with_gate = score(signals, matches, settled, compared, manifest)
            no_gate = score(signals, matches, settled, compared, manifest, skip_key="skip_sem_keltner")
            opened = no_gate.chosen & ~with_gate.chosen
            observed = with_gate.observed
            wins = int(np.count_nonzero(opened & no_gate.win))
            losses = int(np.count_nonzero(opened & ~no_gate.win))
            added = [s is not None and s["skip_full"] and not s.get("skip_sem_keltner", True) for s in signals]
            variants[variant]["keltner_isolado"] = {
                "ciclos_comparados": sum(compared),
                "candidatos_liberados_pela_politica": sum(added),
                "candidatos_sem_cotacao_ou_ticks": sum(a and not o for a, o in zip(added, observed, strict=True)),
                "operacoes_liberadas": wins + losses,
                "wins_liberados": wins,
                "losses_liberados": losses,
                "pnl_incremental_unidades": float(no_gate.profit[opened].sum()) if observed.any() else None,
                "sem_keltner_menos_atual": paired(with_gate, no_gate, days),
            }
        variants[variant]["efeito_de_veto_experimental"] = {
            label: paired(baseline, replace(baseline, chosen=baseline.chosen & ~np.asarray(mask)), days)
            for label, mask in ((COHORT, cohort), (CROSSOVER, crossover))
        }
    return {
        "fonte": "Cotações demo e ticks públicos. Entradas, expirações e retornos hipotéticos.",
        "rubrica": manifest.get("rubric"),
        "politica_comparada": manifest["policy"],
        "relogio_proxy": manifest.get("proxy_clock", "spot_da_proposta_legado"),
        "inicio_utc": epochs[0],
        "fim_exclusivo_utc": epochs[-1] + PERIOD,
        "ciclos_na_grade": len(epochs),
        "ciclos_registrados": len(cycles),
        "variantes": variants,
        "curta_menos_v4": {
            label: paired(portfolios["v4"][label], portfolios["curta"][label], days)
            for label in ("geral", COHORT, CROSSOVER)
        }
        if "v4" in portfolios and "curta" in portfolios
        else {},
    }


def main() -> None:
    """Imprime a avaliação, incluindo resultados pendentes como cobertura ausente."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--output", type=Path, help="Grava o relatório JSON em UTF-8")
    args = parser.parse_args()
    report = summarize(args.events)
    if args.output is None:
        print(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False))
    else:
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
