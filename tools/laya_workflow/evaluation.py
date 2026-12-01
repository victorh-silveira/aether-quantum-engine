"""Metricas fora da amostra, selecao e promocao de checkpoints Laya."""

import json
import math
import time
from pathlib import Path

from scipy.stats import binomtest

from src.infrastructure.inference.laya_checkpoint import LAYA_CONTEXT_VERSION, checkpoint_digest
from src.infrastructure.inference.laya_context import encode_laya_context, validate_laya_usage
from src.infrastructure.inference.laya_decision_adapter import (
    average_symmetric_probs,
    reverse_direction_questions,
)
from tools.laya_workflow.artifacts import file_digest, read_json, read_rows, verify_dataset, write_json


def _validate_raw_probs(raw: dict) -> None:
    """Valida uso sem truncamento e probabilidades finitas de CALL/PUT."""
    validate_laya_usage(raw)
    probabilities = raw.get("answers", {}).get("direction", {}).get("probabilities", {})
    values = [probabilities.get(label) for label in ("CALL", "PUT")]
    if not all(isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in values) or sum(values) <= 0:
        raise ValueError("Probabilidades invalidas na avaliacao; nao usar fallback como evidencia")


def _compute_ece(confs: list[float], hits: list[int], bins: int = 10) -> float:
    """Expected Calibration Error em bins uniformes sobre confianca [0.5, 1.0]."""
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for idx in range(bins):
        lo = idx / bins
        hi = (idx + 1) / bins
        members = [i for i, c in enumerate(confs) if (lo <= c <= hi if idx == bins - 1 else lo <= c < hi)]
        if not members:
            continue
        acc = sum(hits[i] for i in members) / len(members)
        conf = sum(confs[i] for i in members) / len(members)
        ece += (len(members) / n) * abs(acc - conf)
    return ece


def _select_tau(confs: list[float], hits: list[int], payout_rate: float) -> float:
    """Seleciona threshold tau exclusivamente fora do test.jsonl maximizando EV*sqrt(n)."""
    n = len(confs)
    best_tau, best_score = 0.50, -math.inf
    for step in range(50, 72, 2):
        cand_tau = step / 100.0
        sel = [hits[i] for i, c in enumerate(confs) if c >= cand_tau]
        if len(sel) / n < 0.10:
            continue
        acc = sum(sel) / len(sel)
        ev = acc * payout_rate - (1.0 - acc)
        score = ev * math.sqrt(len(sel))
        if score > best_score:
            best_score, best_tau = score, cand_tau
    return best_tau


def predict_rows(agent, rows: list[dict], batch_size: int):
    """Agrupa forwards simetricos preservando ordem, contexto e validacao."""
    if batch_size < 1:
        raise ValueError("Lote de avaliacao invalido")
    started = last = time.perf_counter()
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        states = [json.loads(row["state"]) for row in chunk]
        questions = chunk[0]["questions"]
        if any(row["questions"] != questions for row in chunk):
            raise ValueError("Perguntas diferentes no mesmo lote")
        rev_questions = reverse_direction_questions(questions)
        encoded = [encode_laya_context(agent, state, questions) for state in states]
        budget = max(item[1] for item in encoded)
        if batch_size == 1:
            answers_cp = [agent.system_one(encoded[0][0], questions, max_len=budget)]
            answers_pc = [agent.system_one(encoded[0][0], rev_questions, max_len=budget)]
        else:
            texts = [item[0] for item in encoded]
            answers_cp = agent.predict_batch(texts, questions, batch_size=batch_size, max_len=budget)
            answers_pc = agent.predict_batch(texts, rev_questions, batch_size=batch_size, max_len=budget)
        if len(answers_cp) != len(chunk) or len(answers_pc) != len(chunk):
            raise ValueError("Quantidade de respostas difere do lote")
        yield from zip(chunk, states, answers_cp, answers_pc, strict=True)
        now = time.perf_counter()
        processed = offset + len(chunk)
        if now - last >= 5 or processed == len(rows):
            elapsed = now - started
            rate = processed / elapsed if elapsed > 0 else 0.0
            eta = (
                f"{(len(rows) - processed) / rate / 60:.2f}min"
                if processed >= max(batch_size, 1) and rate > 0
                else "calculando"
            )
            print(
                f"EVAL_PROGRESS | samples={processed}/{len(rows)} speed={rate:.2f}/s "
                f"elapsed={elapsed / 60:.2f}min eta={eta}",
                flush=True,
            )
            last = now


def score_rows(
    agent,
    rows: list[dict],
    *,
    batch_size: int = 1,
    min_payout_rate: float = 0.75,
    tau: float | None = None,
) -> dict:
    """Avalia probabilidade simetrica, Log-Loss, ECE e EV liquido com tau congelado."""
    correct = calls = 0
    brier = log_loss = 0.0
    counts = {"CALL": 0, "PUT": 0}
    hits = {"CALL": 0, "PUT": 0}
    confs: list[float] = []
    hit_flags: list[int] = []
    for row, state, raw_cp, raw_pc in predict_rows(agent, rows, batch_size):
        _validate_raw_probs(raw_cp)
        _validate_raw_probs(raw_pc)
        direction, pc, pp, _ = average_symmetric_probs(raw_cp, raw_pc, state.get("indicators", {}))
        gold = row["expected"]["direction"]
        counts[gold] += 1
        y = int(gold == "CALL")
        hit = int(direction.name == gold)
        hits[gold] += hit
        correct += hit
        calls += int(direction.name == "CALL")
        brier += (pc - y) ** 2
        clipped = min(1.0 - 1e-7, max(1e-7, pc))
        log_loss += -(y * math.log(clipped) + (1 - y) * math.log(1.0 - clipped))
        confs.append(max(pc, pp))
        hit_flags.append(hit)
    n = len(rows)
    if not n or not all(counts.values()):
        raise ValueError("Avaliacao exige amostras de ambas as classes")
    recalls = {label: hits[label] / counts[label] for label in counts}
    used_tau = _select_tau(confs, hit_flags, min_payout_rate) if tau is None else float(tau)
    sel_hits = [hit_flags[i] for i, c in enumerate(confs) if c >= used_tau]
    sel_n = len(sel_hits)
    sel_acc = (sum(sel_hits) / sel_n) if sel_n else 0.0
    sel_ev = (sel_acc * min_payout_rate - (1.0 - sel_acc)) if sel_n else -1.0
    breakeven = 1.0 / (1.0 + min_payout_rate)
    p_val = float(binomtest(sum(sel_hits), sel_n, p=breakeven, alternative="greater").pvalue) if sel_n else 1.0
    return {
        "n": n,
        "accuracy": correct / n,
        "majority": max(counts.values()) / n,
        "balanced_accuracy": sum(recalls.values()) / 2,
        "recall": recalls,
        "brier": brier / n,
        "log_loss": log_loss / n,
        "ece": _compute_ece(confs, hit_flags),
        "predicted_call_fraction": calls / n,
        "selected_tau": used_tau,
        "selective_n": sel_n,
        "selective_coverage": sel_n / n,
        "selective_accuracy": sel_acc,
        "selective_ev": sel_ev,
        "binomial_p_value": p_val,
    }


def promotion_allowed(candidate: dict, baseline: dict) -> bool:
    """Exige equilibrio, calibracao (Log-Loss/ECE), EV liquido positivo e p < 0.05."""
    return bool(
        candidate["n"] == baseline["n"]
        and min(candidate["recall"].values()) >= 0.45
        and 0.35 <= candidate["predicted_call_fraction"] <= 0.65
        and candidate["brier"] <= baseline["brier"]
        and candidate["brier"] < 0.25
        and candidate["log_loss"] <= baseline["log_loss"] - 0.005
        and candidate["ece"] <= 0.02
        and candidate["selective_coverage"] >= 0.10
        and candidate["selective_ev"] > 0.015
        and candidate["binomial_p_value"] < 0.05
    )


def evaluate(directory: Path, run: Path, device: str = "cuda", loader=None) -> dict:
    """Consome o teste final uma unica vez aplicando o tau congelado na selecao."""
    import gc  # noqa: PLC0415

    import laya  # noqa: PLC0415

    manifest = verify_dataset(directory)
    selection = read_json(run / "selection.json")
    candidate_path = run / selection["candidate"]
    if selection["dataset_sha256"] != file_digest(directory / "manifest.json"):
        raise ValueError("Selecao pertence a outro dataset")
    if checkpoint_digest(candidate_path) != selection["checkpoint_sha256"]:
        raise ValueError("Candidato alterado apos selecao")
    marker = directory / "test_consumed.json"
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"candidate": selection["checkpoint_sha256"], "run": str(run.resolve())}, stream)
    frozen_tau = float(selection.get("selected_tau", selection.get("metrics", {}).get("selected_tau", 0.50)))
    loader = loader or (lambda path: laya.load(path, device=device, vegaml=False))
    rows = read_rows(directory / "test.jsonl")
    batch_size = int(selection.get("micro_batch", 1))
    baseline_agent = loader(selection["base_checkpoint"])
    baseline = score_rows(baseline_agent, rows, batch_size=batch_size, tau=frozen_tau)
    del baseline_agent
    gc.collect()
    candidate_agent = loader(str(candidate_path))
    candidate = score_rows(candidate_agent, rows, batch_size=batch_size, tau=frozen_tau)
    report = {
        "baseline": baseline,
        "candidate": candidate,
        "frozen_tau": frozen_tau,
        "approved": promotion_allowed(candidate, baseline),
        "checkpoint_sha256": selection["checkpoint_sha256"],
        "dataset_sha256": selection["dataset_sha256"],
        "label": manifest["label"],
        "context_version": manifest["context_version"],
        "realized_profit_claim": False,
    }
    write_json(run / "evaluation.json", report)
    return report


def promote(directory: Path, run: Path, *, allow_unapproved_override: bool = False) -> dict:
    """Emite aprovacao verificavel sem editar settings ou iniciar o motor."""
    verify_dataset(directory)
    selection = read_json(run / "selection.json")
    report = read_json(run / "evaluation.json")
    if report.get("context_version") != LAYA_CONTEXT_VERSION:
        raise ValueError("Avaliacao com versao de contexto Laya incompativel; use um novo dataset de teste")
    candidate = run / selection["candidate"]
    digest = checkpoint_digest(candidate)
    is_approved = promotion_allowed(report["candidate"], report["baseline"])
    if (
        (not is_approved and not allow_unapproved_override)
        or digest != report["checkpoint_sha256"]
        or digest != selection["checkpoint_sha256"]
        or report["dataset_sha256"] != file_digest(directory / "manifest.json")
    ):
        raise ValueError("Candidato nao aprovado ou artefatos alterados")
    approval = {
        "approved": bool(is_approved),
        "operator_override": bool(not is_approved and allow_unapproved_override),
        "checkpoint_sha256": digest,
        "evaluation_sha256": file_digest(run / "evaluation.json"),
        "context_version": report["context_version"],
        "dataset_sha256": report["dataset_sha256"],
    }
    write_json(candidate / "approval.json", approval)
    return {"approved_checkpoint": str(candidate.resolve()), **approval}
