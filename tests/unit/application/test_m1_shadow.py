"""Ciclos M1 em sombra sem autorização de compras."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import m1_shadow as shadow


def settings():
    """Usa a mesma política de risco do runtime."""
    return json.loads(Path("config/settings.json").read_text(encoding="utf-8"))


def sample(epoch, direction="CALL"):
    """Gera uma cotação pareada com expiração em 60 segundos."""
    return shadow.Sample(
        epoch, 10 - epoch / 60, direction, (0.7, 0.3, 0, 0, 0, 0), 1, 10 - epoch / 60, epoch, 1.78, 1.8
    )


def test_comparacao_com_gate_e_treino_congelado():
    """Duas perdas nos fechamentos armam o gate. Empate por ticks perde nos dois lados."""
    panel = shadow.Panel(settings(), 1000, [(i * 86400 - 300 * 86400, (0.7, 0.3, 0, 0, 0, 0), 1) for i in range(200)])
    for t in (0, 60, 120):
        panel.record(sample(t), [(t + 2, 20), (t + 60, 20)])
    assert panel.books["laya"].trades == 1
    assert panel.books["laya"].balance == 995
    assert panel.books["laya_calibrated"].trades == 1
    assert panel.summary()["status"] == "inconclusivo"
    with pytest.raises(ValueError):
        panel.record(sample(120), [(122, 20), (180, 20)])


def test_lacuna_e_purga():
    """Recusa ticks ausentes e rótulos ainda desconhecidos."""
    panel = shadow.Panel(settings(), 1000, [(0, (0.7, 0.3), 1)])
    with pytest.raises(ValueError):
        panel.record(sample(60), [(62, 1), (120, 2)])
    with pytest.raises(ValueError):
        shadow.label(sample(0), [(4, 2), (60, 1)])
    with pytest.raises(ValueError):
        shadow.label(sample(0), [])
    assert shadow.label(sample(0), [(2, 2), (60, 1)]) == -1


def test_derrapagem_e_isolamento_das_janelas():
    """Uma alta antes da CALL piora a entrada. A purga não transfere o gate."""
    panel = shadow.Panel(settings(), 1000, [(-180, sample(0).features, 1)])
    for t in (0, 60, 120):
        row = sample(t)
        panel.record(replace(row, spot=row.close + 0.16), [(t + 2, 1), (t + 60, 2)])
    assert panel.books["laya"].trades == 0
    panel.record(sample(180), [(182, 1), (240, 2)])
    assert panel.books["laya"].trades == 1
    for t in (28 * 86400, 29 * 86400):
        panel.record(sample(t), [(t + 2, 1), (t + 60, 2)])
    assert panel.counts["laya"] == 5
    assert panel.books["laya"].trades == 0
    assert panel.summary()["models"]["laya"]["trades"] == 1


@pytest.mark.parametrize("gap", [60, 120])
def test_congelamento(gap):
    """Retira a última liquidação quando invade o teste."""
    with pytest.raises(ValueError):
        shadow.Panel(settings(), 1000, [(1, (), 0), (0, (), 0)])
    panel = shadow.Panel(settings(), 1000)
    end = 28 * 86400
    for t in (0, end - gap):
        panel.record(sample(t), [(t + 2, 1), (t + 60, 2)])
    with pytest.raises(ValueError):
        panel.record(sample(t), [(t + 2, 1), (t + 60, 2)])
    panel.record(sample(end), [(end + 2, 1), (end + 60, 2)])
    assert len(panel.boundaries) == int(gap == 120)


@pytest.mark.asyncio
async def test_sombra_sem_compra(monkeypatch):
    """O caso de uso aceita só proposta e histórico e preserva o gate operacional."""
    orch = SimpleNamespace(
        config=settings(),
        logger=MagicMock(),
        trade_handler=SimpleNamespace(laya_demo_account_id="D"),
        ws=SimpleNamespace(send=AsyncMock()),
        market_ws=object(),
    )
    decision = SimpleNamespace(direction=SimpleNamespace(name="PUT"), prob_call=0.3, prob_put=0.7)
    snap = SimpleNamespace(
        close=10, ema_spread_atr=0, rsi_14=50, efficiency_ratio=0, body_atr=1, candle_dir=-1, atr_14=1
    )
    quote = AsyncMock()
    monkeypatch.setattr(shadow, "observe", quote)
    monkeypatch.setattr(shadow, "ticks", AsyncMock(return_value=[(2, 1), (60, 2)]))
    for t in (0, 60, 120):
        monkeypatch.setattr(shadow.time, "time", lambda t=t: t + 1)
        q = {"start": t, "spot": 10, "payout": 1.78}
        quote.return_value = {"call": q, "put": q}
        await shadow.capture(orch, t, snap, decision, 1000)
    assert len(orch._m1_panel.history) == 1
    orch.ws.send.assert_not_called()
    quote.side_effect = ValueError()
    await shadow.capture(orch, 120, snap, decision, 1000)
    orch.logger.warning.assert_called_once()
    orch.trade_handler.laya_demo_account_id = ""
    await shadow.capture(orch, 120, snap, decision, 1000)
    assert quote.await_count == 4
    orch.trade_handler.laya_demo_account_id = "D"
    quote.side_effect = None
    q["start"] = 135
    await shadow.capture(orch, 120, snap, decision, 1000)
    assert orch.logger.warning.call_count == 2
    panel = shadow.Panel(settings(), 1000, [(-180, (0.7, 0.3, 0, 0, 0, 0), 1)])
    orch._m1_panel = panel
    panel.pending.append(sample(0))
    q["start"] = 120
    await shadow.capture(orch, 120, snap, decision, 1000)
    assert panel.counts["laya"] == 1
