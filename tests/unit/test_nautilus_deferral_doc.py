"""Testes de guarda para o adiamento formal do NautilusTrader (Fase 8)."""

from __future__ import annotations

from src.shared.paths import repo_path


def test_nautilus_deferral_docs_and_no_partial_migration() -> None:
    """Garante registro honesto de adiamento, criterios de reabertura e zero dependencia parcial."""
    adr_path = repo_path("docs", "adr", "ADR-006-adiamento-nautilus-trader.md")
    parecer_path = repo_path("docs", "spikes", "parecer-tecnico-nautilus-trader.md")
    old_spike_doc = repo_path("docs", "spikes", "nautilus-trader-feasibility.md")

    assert adr_path.is_file()
    assert parecer_path.is_file()
    assert not old_spike_doc.exists()

    adr_text = adr_path.read_text(encoding="utf-8")
    assert "ADIADO POR DECISAO" in adr_text
    assert "26/12/2026" in adr_text
    assert "Fase 9" in adr_text
    assert "Proibição de migração parcial" in adr_text

    parecer_text = parecer_path.read_text(encoding="utf-8")
    assert "nenhum spike real foi executado" in parecer_text
    assert "local_replay_simulation.py" not in parecer_text
    assert not repo_path("research", "spikes", "nautilus_r10_spike.py").exists()

    for req_name in ("requirements.txt", "requirements-research.txt", "requirements-dev.txt"):
        req_text = repo_path(req_name).read_text(encoding="utf-8").lower()
        assert "nautilus" not in req_text

    for doc_file in repo_path("docs").rglob("*.md"):
        assert "parity_ok: True" not in doc_file.read_text(encoding="utf-8")
