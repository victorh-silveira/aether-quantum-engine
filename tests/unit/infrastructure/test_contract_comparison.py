"""Reconciliação de amostras virtuais sem acesso ao broker."""

from unittest.mock import AsyncMock

import pytest

from src.infrastructure.market import contract_comparison as comparison


@pytest.mark.asyncio
async def test_assinatura_e_conta(monkeypatch):
    conn = AsyncMock()
    connect = AsyncMock(return_value=conn)
    monkeypatch.setattr(comparison.asyncpg, "connect", connect)
    assert (await comparison.compare_official("", [{}]))["missing"] == 0
    connect.assert_not_awaited()
    row = {
        "contract_id": 1,
        "laya_signal_epoch": 60,
        "laya_signal_signature": "test",
        "direction": "CALL",
        "win": False,
        "entry_tick_time": 123,
        "entry_tick": 100.0,
        "exit_tick_time": 182,
        "exit_tick": 100.0,
        "buy_price": 5.0,
    }
    conn.fetch.return_value = [
        row,
        dict(row, contract_id=2, direction="PUT", exit_tick=None),
        dict(row, contract_id=3, laya_signal_signature="other"),
    ]
    samples = [{"contract_id": i, "epoch": 120, "signature": "test", "y": y} for i, y in enumerate([0, None, 1], 1)]
    samples[0].update(entry=[124, 100.25], exit=[183, 100.25], reference={"side": None, "stake": 0})
    result = await comparison.compare_official("", samples)
    first, second = result["pairs"]
    assert first["entry"] == first["exit"] == {"seconds": 1, "price": 0.25}
    assert first["reference"]["same_entry"] is False
    assert first["reference"]["official_stake"] == 5
    assert second["entry"] is second["exit"] is second["reference"]["same_entry"] is None
    assert result["missing"] == result["unresolved"] == 1
    assert result["by_delay"]["CALL:0-4"]["agreement"] == 1
    conn.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_replay_da_execucao_m1_conciliada(monkeypatch):
    """Reproduz os quatro PUT conciliados e mede os desvios dos ticks virtuais."""
    data = (
        (2, 4935.095, 4934.605, 4, 4934.820, 4934.517, True),
        (2, 4936.953, 4937.442, 4, 4937.098, 4937.512, False),
        (2, 4936.544, 4936.653, 4, 4936.586, 4936.598, False),
        (4, 4936.044, 4935.512, 2, 4936.227, 4935.445, True),
    )
    records, samples = [], []
    for i, (delay, entry, exit_, shift, virtual_entry, virtual_exit, win) in enumerate(data, 1):
        boundary = i * 120
        entry_time = boundary + delay
        exit_time = entry_time + 58
        records.append(
            {
                "contract_id": i,
                "laya_signal_epoch": boundary - 60,
                "laya_signal_signature": "sinal",
                "direction": "PUT",
                "win": win,
                "entry_tick_time": entry_time,
                "exit_tick_time": exit_time,
                "entry_tick": entry,
                "exit_tick": exit_,
            }
        )
        samples.append(
            {
                "contract_id": i,
                "epoch": boundary,
                "signature": "sinal",
                "original": "PUT",
                "entry": [entry_time + shift, virtual_entry],
                "exit": [exit_time + shift, virtual_exit],
                "y": -1 if virtual_exit < virtual_entry else 1,
            }
        )
    conn = AsyncMock()
    conn.fetch.return_value = records
    monkeypatch.setattr(comparison.asyncpg, "connect", AsyncMock(return_value=conn))

    result = await comparison.compare_official("", samples)

    assert result["missing"] == result["unresolved"] == 0
    assert result["by_delay"]["PUT:0-4"] == {"n": 4, "agreement": 1}
    assert [row["entry"]["seconds"] for row in result["pairs"]] == [4, 4, 4, 2]
    assert [row["exit"]["seconds"] for row in result["pairs"]] == [4, 4, 4, 2]
    assert all(row["reference"]["same_entry"] is None for row in result["pairs"])


def test_replay_paridade_por_fronteira():
    ref = {"side": "PUT", "stake": 4.50}
    veto = {"side": None, "stake": 0}
    samples = [
        {"epoch": 60, "demo_status": "skipped", "reference": veto},
        {"epoch": 120, "demo_status": "skipped", "reference": ref},
        {"epoch": 180, "demo_status": "pending", "reference": veto},
        {"epoch": 240, "demo_status": "filled", "reference": ref},
        {"epoch": 300, "demo_status": "filled", "reference": ref},
        {"epoch": 360, "demo_status": "filled"},
        {"epoch": 420, "demo_status": "filled", "reference": ref},
        {"epoch": 480, "demo_status": "filled", "reference": ref},
        {"epoch": 540, "reference": ref},
    ]
    pairs = [
        {"epoch": 240, "reference": {"same_entry": True, "official_stake": 4.50}},
        {"epoch": 300, "reference": {"same_entry": True, "official_stake": 5.00}},
        {"epoch": 420, "reference": {"same_entry": False, "official_stake": 4.50}},
        {"epoch": 480, "reference": {"same_entry": True, "official_stake": None}},
    ]

    result = comparison.compare_demo_cycles(samples, {"pairs": pairs})

    assert result["counts"] == {"igual": 2, "divergente": 3, "inconclusivo": 4}
    assert result["cycles"][4]["stake_delta"] == -0.50


@pytest.mark.asyncio
async def test_replay_reancora_compra_das_1340_sem_apagar_desvio(monkeypatch):
    conn = AsyncMock()
    monkeypatch.setattr(comparison.asyncpg, "connect", AsyncMock(return_value=conn))
    conn.fetch.return_value = [
        {
            "contract_id": 1,
            "laya_signal_epoch": 1797860340,
            "laya_signal_signature": "replay",
            "direction": "CALL",
            "entry_tick_time": 1797860404,
            "entry_tick": 4944.974,
            "exit_tick_time": 1797860462,
            "exit_tick": 4945.010,
            "buy_price": 94.70,
            "win": True,
        }
    ]
    sample = {
        "contract_id": 1,
        "epoch": 1797860400,
        "signature": "replay",
        "entry": [1797860408, 4944.908],
        "exit": [1797860466, 4944.900],
        "y": -1,
        "original": "CALL",
        "demo_status": "filled",
        "reference": {"side": "CALL", "stake": 94.70},
    }
    result = await comparison.compare_official("", [sample])
    pair = result["pairs"][0]
    assert pair["entry"]["seconds"] == pair["exit"]["seconds"] == 4
    assert pair["official_clock_replay"] == {"side": "CALL", "win": True, "agreement": True}
    assert result["by_delay"]["CALL:0-4"]["agreement"] == 0
    assert comparison.compare_demo_cycles([sample], result)["counts"] == {"igual": 1}
    sample["original"] = "PUT"
    opposite = await comparison.compare_official("", [sample])
    assert opposite["pairs"][0]["official_clock_replay"] == {"side": "PUT", "win": False, "agreement": None}


def test_replay_1554_preserva_stake_e_dois_relogios():
    sample = {
        "epoch": 1797868440,
        "original": "CALL",
        "demo_status": "filled",
        "reference": {"side": "CALL", "stake": 90.0},
        "entry": [1797868448, 4944.859],
        "exit": [1797868506, 4944.742],
    }
    contract = {
        "contract_id": 1,
        "direction": "CALL",
        "buy_price": 81.11,
        "payout": 144.59,
        "entry_tick_time": 1797868444,
        "entry_tick": 4944.674,
        "exit_tick_time": 1797868502,
        "exit_tick": 4945.126,
        "win": True,
    }
    pair = comparison._comparison(sample, contract)
    assert pair["entry"]["seconds"] == pair["exit"]["seconds"] == 4
    assert pair["official_clock_replay"]["win"] is True
    assert pair["official_clock_replay"]["pnl_at_official_stake"] == 63.48
    replay = comparison.compare_demo_cycles([sample], {"pairs": [pair]})
    assert replay["cycles"][0]["stake_delta"] == 8.89
    assert replay["counts"] == {"divergente": 1}
    sample["original"] = "PUT"
    opposite = comparison._comparison(sample, contract)
    assert "pnl_at_official_stake" not in opposite["official_clock_replay"]
    sample["original"] = "CALL"
    loss = comparison._comparison(sample, dict(contract, win=False, exit_tick=4944.0))
    assert loss["official_clock_replay"]["pnl_at_official_stake"] == -81.11
    no_stake = comparison._comparison(sample, dict(contract, buy_price=None))
    assert "pnl_at_official_stake" not in no_stake["official_clock_replay"]


@pytest.mark.asyncio
async def test_replay_1610_sem_amostra_preserva_compra_e_ticks_oficiais(monkeypatch):
    conn = AsyncMock()
    monkeypatch.setattr(comparison.asyncpg, "connect", AsyncMock(return_value=conn))
    conn.fetch.return_value = [
        {
            "contract_id": 1,
            "laya_signal_epoch": 1797869340,
            "laya_signal_signature": "demo",
            "direction": "CALL",
            "entry_tick_time": 1797869404,
            "entry_tick": 4946.577,
            "exit_tick_time": 1797869462,
            "exit_tick": 4947.063,
            "buy_price": 81.30,
            "payout": 144.93,
            "win": True,
        }
    ]
    rows = [
        {
            "epoch": 1797869400,
            "signature": None,
            "y": None,
            "contract_id": 1,
            "demo_status": "filled",
            "shadow_gap": "TimeoutError:_check",
        }
    ]
    official = await comparison.compare_official("", rows)
    assert official["missing"] == 0
    pair = official["pairs"][0]
    assert pair["reference"]["official_stake"] == 81.30
    assert pair["entry"] is pair["exit"] is None
    assert pair["official_clock_replay"]["pnl_at_official_stake"] == 63.63
    assert comparison.compare_demo_cycles(rows, official)["counts"] == {"inconclusivo": 1}
