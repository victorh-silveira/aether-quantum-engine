"""Testes unitarios do FeatureVector versionado e familias de ablacao."""

from __future__ import annotations

import pytest

from src.domain.features.feature_vector import FEATURE_FAMILIES, FEATURE_VERSION, FeatureVector


def test_feature_vector_mapeia_nomes_legados_para_semanticos() -> None:
    """Preserva valores exatos ao mapear ema_20->ema_15, rsi_14->rsi_10 e atr_14->atr_8."""
    fv = FeatureVector.from_legacy_snapshot(
        {
            "ema_20": 4940.5,
            "rsi_14": 61.2,
            "atr_14": 0.92,
            "adx_14": 22.1,
            "hurst_14": 0.54,
            "efficiency_ratio": 0.41,
            "session_zscore": -1.15,
            "campo_ignorado": 999.0,
        }
    )
    assert fv.feature_version == FEATURE_VERSION
    assert fv.ema_15 == 4940.5
    assert fv.rsi_10 == 61.2
    assert fv.atr_8 == 0.92
    assert fv.adx_8 == 22.1
    assert fv.hurst_24 == 0.54
    assert fv.efficiency_ratio_8 == 0.41
    assert fv.zscore_36 == -1.15
    assert fv.to_dict()["ema_15"] == 4940.5


def test_feature_vector_extrai_familias_e_valida_nome() -> None:
    """Permite ablacao por familia e rejeita familia desconhecida."""
    fv = FeatureVector.from_legacy_snapshot({"ema_20": 100.0, "atr_14": 1.2})
    for family in FEATURE_FAMILIES:
        subset = fv.to_family_dict(family)
        assert set(subset.keys()) == set(FEATURE_FAMILIES[family])
    with pytest.raises(ValueError, match="desconhecida"):
        fv.to_family_dict("inexistente")
