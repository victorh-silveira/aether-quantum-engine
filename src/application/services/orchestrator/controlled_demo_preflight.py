"""Portao fail-closed de pre-voo e interrupcao para a Fase 10 (demo controlada)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ControlledDemoPreflightInput:
    """Pre-condicoes obrigatorias antes de liberar sessao de demo controlada."""

    fase9_status: str
    manual_approval_actor: str
    manual_approval_date: str
    account_mode: str
    sizing_mode: str
    recovery_enabled: bool
    paroli_enabled: bool
    kelly_alters_stake: bool
    kill_switch_tested: bool
    artifact_digest: str
    expected_artifact_digest: str
    session_limits_active: bool
    daily_limits_active: bool
    interruption_plan_present: bool


@dataclass(frozen=True, slots=True)
class ControlledDemoPreflightResult:
    """Resultado auditavel do pre-voo da Fase 10."""

    allowed: bool
    blocking_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ControlledDemoRuntimeState:
    """Estado de execucao monitorado para interrupcao imediata em demo controlada."""

    stop_loss_hit: bool = False
    daily_limit_hit: bool = False
    drawdown_hit: bool = False
    trade_limit_hit: bool = False
    cooldown_active: bool = False
    kill_switch_active: bool = False
    data_failure: bool = False
    artifact_failure: bool = False
    reconciliation_failure: bool = False


def validate_controlled_demo_preflight(inp: ControlledDemoPreflightInput) -> ControlledDemoPreflightResult:
    """Valida todas as pre-condicoes da Fase 10 em modo fail-closed."""
    reasons: list[str] = []
    if inp.fase9_status != "APROVADO_PARA_REVISAO_MANUAL":
        reasons.append("fase9_nao_aprovada")
    if not inp.manual_approval_actor.strip() or not inp.manual_approval_date.strip():
        reasons.append("aprovacao_manual_ausente")
    if inp.account_mode != "demo":
        reasons.append("conta_nao_demo")
    if inp.sizing_mode != "fixed_min":
        reasons.append("sizing_nao_fixed_min")
    if inp.recovery_enabled:
        reasons.append("recovery_ativo")
    if inp.paroli_enabled:
        reasons.append("paroli_ativo")
    if inp.kelly_alters_stake:
        reasons.append("kelly_alterando_stake")
    if not inp.kill_switch_tested:
        reasons.append("kill_switch_nao_testado")
    if not inp.artifact_digest.strip() or inp.artifact_digest != inp.expected_artifact_digest:
        reasons.append("artefato_hash_invalido")
    if not inp.session_limits_active or not inp.daily_limits_active:
        reasons.append("limites_sessao_dia_inativos")
    if not inp.interruption_plan_present:
        reasons.append("plano_interrupcao_ausente")
    return ControlledDemoPreflightResult(allowed=len(reasons) == 0, blocking_reasons=tuple(reasons))


def should_halt_controlled_demo(state: ControlledDemoRuntimeState) -> tuple[bool, str | None]:
    """Determina pausa/encerramento imediato de compras preservando reconciliacao."""
    checks = (
        (state.stop_loss_hit, "stop_loss"),
        (state.daily_limit_hit, "limite_diario"),
        (state.drawdown_hit, "drawdown_maximo"),
        (state.trade_limit_hit, "limite_operacoes"),
        (state.cooldown_active, "cooldown_ativo"),
        (state.kill_switch_active, "kill_switch_ativo"),
        (state.data_failure, "falha_dados"),
        (state.artifact_failure, "falha_artefato"),
        (state.reconciliation_failure, "falha_reconciliacao"),
    )
    for triggered, reason in checks:
        if triggered:
            return True, reason
    return False, None
