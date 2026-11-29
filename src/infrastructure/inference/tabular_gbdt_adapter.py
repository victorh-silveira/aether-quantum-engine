"""Adapter tabular leve (HistGradientBoosting + calibracao Platt) em CPU."""

from __future__ import annotations

import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection


_FEATURE_NAMES = (
    "ema_spread_atr",
    "ema20_slope",
    "ema50_slope",
    "rsi_7",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_hist_delta",
    "stoch_k",
    "stoch_d",
    "cci_14",
    "cmo_14",
    "williams_r_14",
    "roc_14",
    "adx_14",
    "di_diff_14",
    "adx_20",
    "di_diff_20",
    "atr_ratio",
    "bollinger_pct_b",
    "bollinger_width",
    "keltner_pct_b",
    "hurst_14",
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "candle_dir",
    "streak",
    "session_zscore",
)


class TabularGbdtDecisionAdapter:
    """Implementa LayaDecisionPort com HistGradientBoosting calibrado (< 1 ms)."""

    def __init__(self, parquet_path: str = ".cache/rb200-90d/candles.parquet") -> None:
        self.parquet_path = Path(parquet_path)
        self._clf: HistGradientBoostingClassifier | None = None
        self._platt: LogisticRegression | None = None

    def _ensure_model(self) -> tuple[HistGradientBoostingClassifier, LogisticRegression]:
        """Treina e calibra o classificador tabular sob demanda a partir do parquet."""
        if self._clf is not None and self._platt is not None:
            return self._clf, self._platt
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Parquet de treino ausente: {self.parquet_path}")
        df = pl.read_parquet(self.parquet_path).sort("epoch")
        candles = [
            Candle(
                str(r.get("symbol", "RB200")),
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                float(r["close"]),
                datetime.fromtimestamp(int(r["epoch"]), tz=UTC),
                int(r["epoch"]),
            )
            for r in df.to_dicts()
        ]
        feats: list[list[float]] = []
        targets: list[int] = []
        for idx in range(119, len(candles) - 1):
            curr, nxt = candles[idx], candles[idx + 1]
            if nxt.epoch - curr.epoch != 300 or nxt.close == curr.close:
                continue
            snap = compute_indicators(candles[idx - 119 : idx + 1]).to_dict()
            feats.append([float(snap[name]) for name in _FEATURE_NAMES])
            targets.append(1 if nxt.close > curr.close else 0)
        x = np.asarray(feats, dtype=np.float64)
        y = np.asarray(targets, dtype=np.int64)
        if len(y) < 100:
            raise ValueError("Amostras insuficientes para treinar TabularGbdtDecisionAdapter")
        split = int(len(y) * 0.8)
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=200,
            learning_rate=0.05,
            max_iter=150,
            l2_regularization=1.0,
            random_state=17,
        )
        clf.fit(x[:split], y[:split])
        raw_cal = np.clip(clf.predict_proba(x[split:])[:, 1], 1e-6, 1.0 - 1e-6)
        logits = np.log(raw_cal / (1.0 - raw_cal)).reshape(-1, 1)
        platt = LogisticRegression(C=1.0, max_iter=500, random_state=17)
        platt.fit(logits, y[split:])
        self._clf, self._platt = clf, platt
        logging.getLogger("AETH").info(
            "TABULAR_GBDT | carregado | treino=%d | calibracao=%d | fonte=%s",
            split,
            len(y) - split,
            self.parquet_path,
        )
        return clf, platt

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings: dict[str, Any],
    ) -> LayaDecision:
        """Executa inferencia tabular calibrada em CPU para a vela M5 fechada."""
        _ = (candles, settings)
        t0 = time.perf_counter()
        clf, platt = self._ensure_model()
        vec = np.asarray([[float(indicators.get(name, 0.0)) for name in _FEATURE_NAMES]], dtype=np.float64)
        raw_p = float(np.clip(clf.predict_proba(vec)[0, 1], 1e-6, 1.0 - 1e-6))
        logit = np.asarray([[math.log(raw_p / (1.0 - raw_p))]], dtype=np.float64)
        p_call = float(platt.predict_proba(logit)[0, 1])
        p_put = 1.0 - p_call
        direction = TradeDirection.CALL if p_call >= 0.5 else TradeDirection.PUT
        prob = p_call if direction == TradeDirection.CALL else p_put
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LayaDecision(
            symbol=symbol,
            direction=direction,
            probability=prob,
            prob_call=p_call,
            prob_put=p_put,
            confidence=max(p_call, p_put),
            latency_ms=latency_ms,
            indicators=dict(indicators),
            model_version="hist_gbdt_calibrated",
        )
