"""Testes do pre-voo fail-closed e plano de interrupcao da Fase 10."""

from __future__ import annotations

from dataclasses import replace

from src.application.services.orchestrator.controlled_demo_preflight import (
    ControlledDemoPreflightInput,
    ControlledDemoRuntimeState,
    should_halt_controlled_demo,
    validate_controlled_demo_preflight,
)
from src.shared.paths import repo_path


def _valid_preflight() -> ControlledDemoPreflightInput:
    """Retorna configuracao valida de pre-voo para demo controlada."""
    return ControlledDemoPreflightInput(
        fase9_status="APROVADO_PARA_REVISAO_MANUAL",
        manual_approval_actor="victor",
        manual_approval_date="2027-01-25",
        account_mode="demo",
        sizing_mode="fixed_min",
        recovery_enabled=False,
        paroli_enabled=False,
        kelly_alters_stake=False,
        kill_switch_tested=True,
        artifact_digest="sha-frozen",
        expected_artifact_digest="sha-frozen",
        session_limits_active=True,
        daily_limits_active=True,
        interruption_plan_present=True,
    )


def test_controlled_demo_preflight_blocks_all_invalid_preconditions() -> None:
    """Valida liberacao apenas quando todas as pre-condicoes sao atendidas."""
    base = _valid_preflight()
    ok = validate_controlled_demo_preflight(base)
    assert ok.allowed is True
    assert ok.blocking_reasons == ()

    cases = [
        (replace(base, fase9_status="PENDENTE_TEMPORAL"), "fase9_nao_aprovada"),
        (replace(base, manual_approval_actor=""), "aprovacao_manual_ausente"),
        (replace(base, account_mode="real"), "conta_nao_demo"),
        (replace(base, sizing_mode="kelly"), "sizing_nao_fixed_min"),
        (replace(base, recovery_enabled=True), "recovery_ativo"),
        (replace(base, paroli_enabled=True), "paroli_ativo"),
        (replace(base, kelly_alters_stake=True), "kelly_alterando_stake"),
        (replace(base, kill_switch_tested=False), "kill_switch_nao_testado"),
        (replace(base, artifact_digest="other"), "artefato_hash_invalido"),
        (replace(base, session_limits_active=False), "limites_sessao_dia_inativos"),
        (replace(base, interruption_plan_present=False), "plano_interrupcao_ausente"),
    ]
    for mutated, expected_reason in cases:
        res = validate_controlled_demo_preflight(mutated)
        assert res.allowed is False
        assert expected_reason in res.blocking_reasons


def test_should_halt_controlled_demo_and_protocol_docs() -> None:
    """Cobre todos os gatilhos de interrupcao e existencia dos documentos da Fase 10."""
    assert should_halt_controlled_demo(ControlledDemoRuntimeState()) == (False, None)
    for field_name, reason in (
        ("stop_loss_hit", "stop_loss"),
        ("daily_limit_hit", "limite_diario"),
        ("drawdown_hit", "drawdown_maximo"),
        ("trade_limit_hit", "limite_operacoes"),
        ("cooldown_active", "cooldown_ativo"),
        ("kill_switch_active", "kill_switch_ativo"),
        ("data_failure", "falha_dados"),
        ("artifact_failure", "falha_artefato"),
        ("reconciliation_failure", "falha_reconciliacao"),
    ):
        halted, got = should_halt_controlled_demo(replace(ControlledDemoRuntimeState(), **{field_name: True}))
        assert halted is True
        assert got == reason

    plan_doc = repo_path("docs", "protocols", "FASE-10-DEMO-CONTROLADA-E-PLANO-INTERRUPCAO.md")
    matrix_doc = repo_path("docs", "MATRIZ-CONFORMIDADE-ATUALIZADA.md")
    assert plan_doc.is_file()
    assert matrix_doc.is_file()
    assert "BLOQUEADA_ATE_APROVACAO_FASE_9" in plan_doc.read_text(encoding="utf-8")
    assert "ADIADO POR DECISAO" in matrix_doc.read_text(encoding="utf-8")
