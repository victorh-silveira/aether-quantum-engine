"""Politica linear pura LogL2 para USDJPY M15 sem dependencias externas."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from src.domain.models.linear_order import LinearSide
from src.domain.models.market_data import Candle


@dataclass(frozen=True, slots=True)
class LinearSignal:
    """Sinal direcional gerado pelo modelo linear calibrado."""

    side: LinearSide | None
    prob_up: float
    margin: float
    reason: str


def _mean(vals: list[float]) -> float:
    """Calcula media aritmetica simples."""
    return sum(vals) / len(vals)


def _std(vals: list[float]) -> float:
    """Calcula desvio-padrao populacional em Python puro."""
    mu = _mean(vals)
    return math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))


def extract_linear_m15_features(candles: list[Candle]) -> tuple[float, ...] | None:
    """Extrai os 18 atributos causais M15 em Python puro a partir de velas fechadas."""
    if len(candles) < 50:
        return None
    window = candles[-50:]
    rets: list[float] = []
    rngs: list[float] = []
    for idx in range(1, len(window)):
        prev_c = float(window[idx - 1].close)
        cur_c = float(window[idx].close)
        cur_h = float(window[idx].high)
        cur_l = float(window[idx].low)
        if prev_c <= 0.0 or cur_c <= 0.0:
            return None
        rets.append(math.log(cur_c / prev_c))
        rngs.append((cur_h - cur_l) / prev_c)

    w = rets[-48:]
    v = rngs[-48:]
    last = window[-1]
    span = max(float(last.high) - float(last.low), 1e-9)
    body = (float(last.close) - float(last.open)) / span
    up_wick = (float(last.high) - max(float(last.open), float(last.close))) / span
    dn_wick = (min(float(last.open), float(last.close)) - float(last.low)) / span
    hr = datetime.fromtimestamp(int(last.epoch), tz=UTC).hour
    v_mean = max(_mean(v), 1e-9)

    return (
        w[-1],
        w[-2],
        w[-3],
        _mean(w[-5:]),
        _mean(w[-12:]),
        _mean(w),
        _std(w[-5:]),
        _std(w[-12:]),
        _std(w),
        v[-1],
        _mean(v[-5:]),
        _mean(v[-12:]),
        v[-1] / v_mean,
        body,
        up_wick,
        dn_wick,
        math.sin(2.0 * math.pi * hr / 24.0),
        math.cos(2.0 * math.pi * hr / 24.0),
    )


@dataclass(frozen=True, slots=True)
class LinearLogL2Model:
    """Modelo logistico L2 serializado em JSON puro para inferencia deterministica."""

    symbol: str
    granularity_seconds: int
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    margin_threshold: float
    model_version: str

    def predict_proba_up(self, features: tuple[float, ...]) -> float:
        """Calcula probabilidade de alta via padronizacao + sigmoide."""
        if (
            len(features) != len(self.weights)
            or len(self.mean) != len(self.weights)
            or len(self.scale) != len(self.weights)
        ):
            raise ValueError("Dimensao de features incompativel com o modelo LogL2")
        z = float(self.bias)
        for x, m, s, w in zip(features, self.mean, self.scale, self.weights, strict=True):
            denom = 1.0 if s == 0.0 else s
            z += ((x - m) / denom) * w
        z_clipped = max(-50.0, min(50.0, z))
        return 1.0 / (1.0 + math.exp(-z_clipped))

    def decide(
        self,
        candles: list[Candle],
        *,
        spread_bps: float = 0.5,
        max_spread_bps: float = 1.5,
    ) -> LinearSignal:
        """Avalia spread, features causais e margem minima retornando sinal linear."""
        if spread_bps > max_spread_bps:
            return LinearSignal(None, 0.5, 0.0, "spread_acima_limite")
        features = extract_linear_m15_features(candles)
        if features is None:
            return LinearSignal(None, 0.5, 0.0, "historico_insuficiente")
        prob_up = self.predict_proba_up(features)
        margin = abs(prob_up - 0.5)
        if margin < self.margin_threshold:
            return LinearSignal(None, prob_up, margin, "margem_insuficiente")
        side = LinearSide.LONG if prob_up >= 0.5 else LinearSide.SHORT
        return LinearSignal(side, prob_up, margin, "ok")

    def to_dict(self) -> dict[str, Any]:
        """Serializa o modelo e anexa hash SHA-256 canonico."""
        core: dict[str, Any] = {
            "symbol": self.symbol,
            "granularity_seconds": self.granularity_seconds,
            "mean": list(self.mean),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "bias": self.bias,
            "margin_threshold": self.margin_threshold,
            "model_version": self.model_version,
        }
        digest = sha256(
            json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return {**core, "sha256": digest}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LinearLogL2Model:
        """Carrega e valida integridade SHA-256 do artefato JSON."""
        expected = payload.get("sha256")
        core = {
            k: payload[k]
            for k in (
                "symbol",
                "granularity_seconds",
                "mean",
                "scale",
                "weights",
                "bias",
                "margin_threshold",
                "model_version",
            )
        }
        digest = sha256(
            json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if expected != digest:
            raise ValueError("Hash SHA-256 do artefato linear invalido")
        return cls(
            symbol=str(core["symbol"]),
            granularity_seconds=int(core["granularity_seconds"]),
            mean=tuple(float(x) for x in core["mean"]),
            scale=tuple(float(x) for x in core["scale"]),
            weights=tuple(float(x) for x in core["weights"]),
            bias=float(core["bias"]),
            margin_threshold=float(core["margin_threshold"]),
            model_version=str(core["model_version"]),
        )
