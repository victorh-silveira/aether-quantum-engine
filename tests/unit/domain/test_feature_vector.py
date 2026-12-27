"""Testes unitarios de schema estrito, ordem canonica, Parquet e matriz de treino do FeatureVector."""

from __future__ import annotations

import math

import pytest

from src.domain.features.builder import compute_feature_vector
from src.domain.features.feature_vector import (
    CANONICAL_FEATURE_ORDER,
    FEATURE_VERSION,
    FeatureSchemaError,
    FeatureVector,
)
from src.domain.models.market_data import Candle
from src.research.datasets.parquet_exporter import feature_vectors_to_rows
from src.research.training.models import extract_feature_matrix


def _sample_candles(n: int = 250) -> list[Candle]:
    return [
        Candle(
            symbol="R_10",
            time=1_700_000_000 + i * 60,
            epoch=1_700_000_000 + i * 60,
            open=100.0 + i * 0.05,
            high=100.2 + i * 0.05,
            low=99.8 + i * 0.05,
            close=100.1 + i * 0.05,
        )
        for i in range(n)
    ]


def test_feature_vector_strict_schema_and_causality() -> None:
    """Rejeita feature ausente, desconhecida, NaN, inf, booleano, versao e timestamp futuro."""
    base = dict.fromkeys(CANONICAL_FEATURE_ORDER, 1.0)
    base["feature_version"] = FEATURE_VERSION

    fv = FeatureVector.from_mapping(base, strict=True, boundary_epoch=2000, feature_timestamp_epoch=2000.0)
    assert fv.to_canonical_tuple() == (1.0,) * len(CANONICAL_FEATURE_ORDER)
    assert list(fv.to_canonical_dict().keys()) == list(CANONICAL_FEATURE_ORDER)
    assert len(fv.feature_hash()) == 16
    assert fv.feature_hash() == FeatureVector.from_mapping(base).feature_hash()

    with pytest.raises(FeatureSchemaError, match="feature_version"):
        FeatureVector.from_mapping({**base, "feature_version": "fv-m1-v0"})

    with pytest.raises(FeatureSchemaError, match="feature_version"):
        FeatureVector(feature_version="fv-m1-v0")

    non_strict = FeatureVector.from_mapping({"ema_15": 2.0}, strict=False)
    assert non_strict.ema_15 == 2.0

    with pytest.raises(FeatureSchemaError, match="desconhecidas"):
        FeatureVector.from_mapping({**base, "extra_col": 1.0}, strict=True)

    missing_payload = dict(base)
    missing_payload.pop("ema_15")
    with pytest.raises(FeatureSchemaError, match="ausentes"):
        FeatureVector.from_mapping(missing_payload, strict=True)

    for bad_val in (math.nan, math.inf, -math.inf, True, "1.0"):
        with pytest.raises(FeatureSchemaError, match="invalida"):
            FeatureVector.from_mapping({**base, "ema_15": bad_val})

    with pytest.raises(FeatureSchemaError, match="boundary_epoch"):
        FeatureVector(feature_version=FEATURE_VERSION, boundary_epoch=True)  # type: ignore[arg-type]

    with pytest.raises(FeatureSchemaError, match="feature_timestamp_epoch invalido"):
        FeatureVector(feature_version=FEATURE_VERSION, feature_timestamp_epoch=math.nan)

    with pytest.raises(FeatureSchemaError, match="posterior"):
        FeatureVector.from_mapping(base, boundary_epoch=1000, feature_timestamp_epoch=1001.0)

    with pytest.raises(FeatureSchemaError, match="legada invalida"):
        FeatureVector.from_legacy_snapshot({"ema_20": math.nan})

    with pytest.raises(FeatureSchemaError, match="ausentes na conversao estrita"):
        FeatureVector.from_legacy_snapshot({"close": 100.0}, strict=True)

    assert FeatureVector.from_canonical_or_legacy(fv) is fv
    canon_dict = fv.to_canonical_dict()
    canon_dict["rsi_4"] = 73.5
    canon_dict["ema_3"] = 101.25
    fv_from_canon = FeatureVector.from_canonical_or_legacy(canon_dict)
    assert fv_from_canon.rsi_4 == 73.5
    assert fv_from_canon.ema_3 == 101.25

    with pytest.raises(FeatureSchemaError, match="ausentes em modo estrito"):
        FeatureVector.from_canonical_or_legacy({"ema_3": 101.25})

    fv_from_legacy = FeatureVector.from_canonical_or_legacy({"ema_20": 99.5})
    assert fv_from_legacy.ema_15 == 99.5

    with pytest.raises(ValueError, match="Familia"):
        fv.to_family_dict("desconhecida")


def test_compute_feature_vector_parquet_rows_and_training_matrix() -> None:
    """Integra compute_feature_vector, exportacao Parquet e extracao de matriz por familia."""
    candles = _sample_candles(250)
    fv = compute_feature_vector(candles, {"data_handler": {"micro_granularity": 60}})
    assert fv.feature_version == FEATURE_VERSION
    assert fv.boundary_epoch == candles[-1].epoch + 60
    assert fv.to_dict()["feature_version"] == FEATURE_VERSION
    assert set(fv.to_family_dict("trend").keys()) == {
        "ema_3",
        "ema_8",
        "ema_15",
        "ema_21",
        "ema_50",
        "ema_15_50_spread_atr",
        "ema_8_slope_atr",
        "ema_15_slope_atr",
        "ema_50_slope_atr",
        "distance_ema_15_atr",
    }

    rows = feature_vectors_to_rows([fv], rubric_version="contract-m1-v1", rubric_hash="abc123")
    assert len(rows) == 1
    assert rows[0]["feature_version"] == FEATURE_VERSION
    assert rows[0]["rubric_version"] == "contract-m1-v1"
    assert rows[0]["rubric_hash"] == "abc123"
    assert "ema_20" not in rows[0]
    assert "ema_15" in rows[0]

    mat_all, cols_all = extract_feature_matrix([fv])
    assert mat_all.shape == (1, len(CANONICAL_FEATURE_ORDER))
    assert cols_all == CANONICAL_FEATURE_ORDER

    mat_trend, cols_trend = extract_feature_matrix([fv], families=["trend"])
    assert mat_trend.shape == (1, 10)
    assert len(cols_trend) == 10

    mat_empty, cols_empty = extract_feature_matrix([])
    assert mat_empty.shape == (0, len(CANONICAL_FEATURE_ORDER))
    assert cols_empty == CANONICAL_FEATURE_ORDER

    with pytest.raises(ValueError, match="Familia"):
        extract_feature_matrix([fv], families=["invalida"])

    with pytest.raises(FeatureSchemaError, match="feature_version"):
        extract_feature_matrix([fv], expected_version="fv-m1-v99")

    from pathlib import Path
    from tempfile import TemporaryDirectory

    from src.infrastructure.inference.rubric_config import load_rubric_config

    with TemporaryDirectory() as tmp:
        bad_rubric = Path(tmp) / "bad.json"
        bad_rubric.write_text(
            '{"rubric_version":"v1","feature_version":"fv-m1-v1","target":"t","thresholds":{"x":true}}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Limiar invalido"):
            load_rubric_config(bad_rubric)
