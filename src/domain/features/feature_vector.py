"""FeatureVector imutavel e versionado com nomes reais dos periodos M1."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from src.domain.features.schema import (
    CANONICAL_FEATURE_ORDER,
    FEATURE_FAMILIES,
    FEATURE_VERSION,
    LEGACY_NEUTRAL_DEFAULTS,
    LEGACY_TO_SEMANTIC,
    FeatureSchemaError,
)


__all__ = [
    "CANONICAL_FEATURE_ORDER",
    "FEATURE_FAMILIES",
    "FEATURE_VERSION",
    "FeatureSchemaError",
    "FeatureVector",
]


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Representacao imutavel e versionada das features causais de uma fronteira M1."""

    feature_version: str
    close: float = 0.0
    ema_3: float = 0.0
    ema_8: float = 0.0
    ema_15: float = 0.0
    ema_21: float = 0.0
    ema_50: float = 0.0
    ema_15_50_spread_atr: float = 0.0
    ema_8_slope_atr: float = 0.0
    ema_15_slope_atr: float = 0.0
    ema_50_slope_atr: float = 0.0
    distance_ema_15_atr: float = 0.0
    rsi_4: float = 0.0
    rsi_10: float = 0.0
    macd_line: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    macd_hist_delta: float = 0.0
    stoch_k: float = 0.0
    stoch_d: float = 0.0
    cci_8: float = 0.0
    cmo_7: float = 0.0
    williams_r_6: float = 0.0
    roc_2: float = 0.0
    roc_7: float = 0.0
    atr_8: float = 0.0
    atr_34: float = 0.0
    atr_ratio: float = 0.0
    bollinger_pct_b_16: float = 0.0
    bollinger_width_16: float = 0.0
    keltner_pct_b: float = 0.0
    squeeze: float = 0.0
    zscore_36: float = 0.0
    adx_8: float = 0.0
    plus_di_8: float = 0.0
    minus_di_8: float = 0.0
    di_diff_8: float = 0.0
    adx_12: float = 0.0
    plus_di_12: float = 0.0
    minus_di_12: float = 0.0
    di_diff_12: float = 0.0
    hurst_24: float = 0.0
    efficiency_ratio_8: float = 0.0
    body_atr: float = 0.0
    upper_wick_atr: float = 0.0
    lower_wick_atr: float = 0.0
    clv: float = 0.0
    candle_dir: float = 0.0
    streak: float = 0.0
    boundary_epoch: int | None = None
    feature_timestamp_epoch: float | None = None

    def __post_init__(self) -> None:
        """Valida versao, tipos finitos e integridade causal das features."""
        if self.feature_version != FEATURE_VERSION:
            raise FeatureSchemaError(f"feature_version incompativel: {self.feature_version!r}")
        for name in CANONICAL_FEATURE_ORDER:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(float(val)):
                raise FeatureSchemaError(f"Feature invalida ou nao finita: {name}={val!r}")
        if self.boundary_epoch is not None and (
            isinstance(self.boundary_epoch, bool) or not isinstance(self.boundary_epoch, int)
        ):
            raise FeatureSchemaError("boundary_epoch deve ser inteiro")
        if self.feature_timestamp_epoch is not None and (
            isinstance(self.feature_timestamp_epoch, bool)
            or not isinstance(self.feature_timestamp_epoch, (int, float))
            or not isfinite(float(self.feature_timestamp_epoch))
        ):
            raise FeatureSchemaError("feature_timestamp_epoch invalido")
        if (
            self.boundary_epoch is not None
            and self.feature_timestamp_epoch is not None
            and float(self.feature_timestamp_epoch) > float(self.boundary_epoch)
        ):
            raise FeatureSchemaError("feature_timestamp_epoch posterior a boundary_epoch")

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        *,
        strict: bool = True,
        expected_version: str = FEATURE_VERSION,
        boundary_epoch: int | None = None,
        feature_timestamp_epoch: float | None = None,
    ) -> FeatureVector:
        """Constroi FeatureVector validando schema estrito, tipos e causalidade."""
        ver = data.get("feature_version", None if strict else expected_version)
        if ver != expected_version:
            raise FeatureSchemaError(f"feature_version incompativel: {ver!r}")
        if strict:
            allowed = set(CANONICAL_FEATURE_ORDER) | {"feature_version", "boundary_epoch", "feature_timestamp_epoch"}
            unknown = sorted(set(data.keys()) - allowed)
            if unknown:
                raise FeatureSchemaError(f"Features desconhecidas em modo estrito: {unknown}")
            missing = [name for name in CANONICAL_FEATURE_ORDER if name not in data]
            if missing:
                raise FeatureSchemaError(f"Features ausentes em modo estrito: {missing}")
        parsed = {name: data[name] for name in CANONICAL_FEATURE_ORDER if name in data}
        eff_boundary = boundary_epoch if boundary_epoch is not None else data.get("boundary_epoch")
        eff_ts = feature_timestamp_epoch if feature_timestamp_epoch is not None else data.get("feature_timestamp_epoch")
        return cls(
            feature_version=str(ver),
            boundary_epoch=eff_boundary,
            feature_timestamp_epoch=eff_ts,
            **parsed,
        )

    @classmethod
    def from_legacy_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        strict: bool = False,
        boundary_epoch: int | None = None,
        feature_timestamp_epoch: float | None = None,
    ) -> FeatureVector:
        """Conversor explicito de registros legados para nomes semanticos canonicos."""
        mapped: dict[str, float] = {} if strict else dict(LEGACY_NEUTRAL_DEFAULTS)
        for legacy_key, semantic_key in LEGACY_TO_SEMANTIC.items():
            if legacy_key in snapshot:
                raw = snapshot[legacy_key]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not isfinite(float(raw)):
                    raise FeatureSchemaError(f"Feature legada invalida: {legacy_key}={raw!r}")
                mapped[semantic_key] = float(raw)
        if strict:
            missing = [name for name in CANONICAL_FEATURE_ORDER if name not in mapped]
            if missing:
                raise FeatureSchemaError(f"Features ausentes na conversao estrita: {missing}")
        return cls(
            feature_version=FEATURE_VERSION,
            boundary_epoch=boundary_epoch,
            feature_timestamp_epoch=feature_timestamp_epoch,
            **mapped,
        )

    @classmethod
    def from_canonical_or_legacy(
        cls,
        data: FeatureVector | Mapping[str, Any],
        *,
        strict_canonical: bool = True,
        strict_legacy: bool = False,
        boundary_epoch: int | None = None,
        feature_timestamp_epoch: float | None = None,
    ) -> FeatureVector:
        """Constroi FeatureVector preservando instancia ou distinguindo dict canonico de legado."""
        if isinstance(data, FeatureVector):
            return data
        semantic_only = frozenset(CANONICAL_FEATURE_ORDER) - frozenset(LEGACY_TO_SEMANTIC.keys())
        if "feature_version" in data or any(key in semantic_only for key in data):
            payload = dict(data)
            payload.setdefault("feature_version", FEATURE_VERSION)
            return cls.from_mapping(
                payload,
                strict=strict_canonical,
                boundary_epoch=boundary_epoch,
                feature_timestamp_epoch=feature_timestamp_epoch,
            )
        return cls.from_legacy_snapshot(
            data,
            strict=strict_legacy,
            boundary_epoch=boundary_epoch,
            feature_timestamp_epoch=feature_timestamp_epoch,
        )

    def to_canonical_tuple(self) -> tuple[float, ...]:
        """Retorna valores na ordem canonica deterministica."""
        return tuple(float(getattr(self, name)) for name in CANONICAL_FEATURE_ORDER)

    def to_canonical_dict(self) -> dict[str, float]:
        """Retorna dicionario ordenado pela ordem canonica deterministica."""
        return {name: float(getattr(self, name)) for name in CANONICAL_FEATURE_ORDER}

    def feature_hash(self) -> str:
        """Calcula hash SHA-256 curto e deterministico do vetor versionado."""
        payload = json.dumps(
            {"feature_version": self.feature_version, "features": self.to_canonical_dict()},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Retorna dicionario serializavel com versao explicita."""
        return asdict(self)

    def to_family_dict(self, family: str) -> dict[str, float]:
        """Extrai apenas as features da familia informada para estudos de ablacao."""
        if family not in FEATURE_FAMILIES:
            raise ValueError(f"Familia de features desconhecida: {family}")
        return {name: float(getattr(self, name)) for name in FEATURE_FAMILIES[family]}
