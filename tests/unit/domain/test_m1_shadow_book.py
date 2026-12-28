"""Regressões da carteira retrospectiva por modelo."""

import json
from pathlib import Path

from src.domain.services.m1_shadow_book import ShadowBook


def test_gate_e_recuperacao() -> None:
    """Mantém gatilho após veto, reinicia em lacuna e recupera perda com ganho."""
    config = json.loads(Path("config/settings.json").read_text())
    config["laya"]["virtual_loss"]["enabled"] = True
    config["laya"]["virtual_loss"]["threshold"] = 2
    book = ShadowBook(config, 1000)
    for t, score in [(0, 0.6), (60, 0.6), (120, 0.50), (240, 0.6), (300, 0.6), (360, 0.52)]:
        assert book.step(t, 100, "PUT", score, 0.9, won=True) == 0
    assert book.step(420, 100, "PUT", 0.6, 1, won=True, allowed=False) == 0
    assert book.step(480, 100, "PUT", 0.6, 1, won=False) == -5
    assert book.step(540, 100, "CALL", 0.6, 1, won=True) == 0
    assert book.step(600, 99, "CALL", 0.6, 1, won=True) == 0
    assert book.step(660, 98, "CALL", 0.6, 1, won=True) == 9.95
    assert (book.trades, book.wins, book.balance, book.drawdown) == (2, 1, 1004.95, 0.005)


def test_teto() -> None:
    """Verifica o limite por ordem durante perdas sucessivas sem filtro virtual."""
    config = json.loads(Path("config/settings.json").read_text())
    config["risk_management"]["recovery"]["enabled"] = True
    config["laya"]["virtual_loss"]["enabled"] = False
    config["laya"]["virtual_loss"]["reset_on_demo_settle"] = False
    book = ShadowBook(config, 1000)
    assert book.step(-60, 100, "CALL", 0.6, 0, won=True) == 0
    for t in range(0, 1200, 60):
        cap = book.balance * 0.01
        assert 0 < -book.step(t, 100, "CALL", 0.75, 0.9, won=False) <= cap + 1e-9
    assert book.balance < 980
    assert book.trades == 20
