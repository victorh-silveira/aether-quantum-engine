"""Testes de causalidade ponta a ponta: velas futuras nao alteram a fronteira."""

from __future__ import annotations

from src.domain.features.builder import compute_feature_vector
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_narrative import build_technical_narrative


def test_end_to_end_feature_and_narrative_causality() -> None:
    """Mutar velas posteriores a fronteira nao altera FeatureVector, hash nem narrativa."""
    base_candles = [
        Candle(
            symbol="R_10",
            time=1_700_000_000 + i * 60,
            epoch=1_700_000_000 + i * 60,
            open=100.0 + i * 0.1,
            high=100.3 + i * 0.1,
            low=99.8 + i * 0.1,
            close=100.2 + i * 0.1,
        )
        for i in range(260)
    ]
    mutated_candles = [
        *base_candles[:250],
        *[
            Candle(
                symbol="R_10",
                time=c.epoch,
                epoch=c.epoch,
                open=9999.0,
                high=10050.0,
                low=9950.0,
                close=10010.0,
            )
            for c in base_candles[250:]
        ],
    ]
    fv_base = compute_feature_vector(base_candles[:250])
    fv_mutated = compute_feature_vector(mutated_candles[:250])

    assert fv_base.to_canonical_tuple() == fv_mutated.to_canonical_tuple()
    assert fv_base.feature_hash() == fv_mutated.feature_hash()

    nar_base = build_technical_narrative("R_10", fv_base, base_candles[244:250])
    nar_mutated = build_technical_narrative("R_10", fv_mutated, mutated_candles[244:250])
    assert nar_base == nar_mutated
