"""Rubrica direcional da próxima vela fechada."""

from typing import Any

from src.infrastructure.inference.rubric_config import load_rubric_config


__all__ = ["contract_questions", "laya_questions", "load_rubric_config"]


def laya_questions(period_seconds: int) -> dict[str, Any]:
    """Monta o alvo na escala das velas que compõem a entrada."""
    timeframe = f"M{period_seconds // 60}"
    return {
        "direction": {
            "type": "choice",
            "instructions": (
                f"Use `analysis` to compare the next R_10 {timeframe} close with the latest completed close. "
                "Is the next close higher (CALL) or lower (PUT)? Weigh continuation against reversal."
            ),
            "criteria": {
                "CALL": "The next close is higher than the latest close: sustained upward pressure or a confirmed rebound.",
                "PUT": "The next close is lower than the latest close: sustained downward pressure or a confirmed decline.",
            },
        }
    }


def contract_questions() -> dict[str, Any]:
    """Compara entrada e saída contratuais, preservando a ordem reversível."""
    return {
        "direction": {
            "type": "choice",
            "instructions": "Use analysis and recent closed candles to estimate an R_10 contract entered now. "
            "Relative to the entry tick, is the exit tick after 60 seconds higher (CALL) or lower (PUT)? "
            "Do not target a candle boundary. A tie loses either side.",
            "criteria": {
                "CALL": "The exit tick exceeds the entry tick.",
                "PUT": "The exit tick is below the entry tick.",
            },
        }
    }


def neutral_analysis(indicators: dict[str, float]) -> str:
    """Expõe medidas sem recomendações direcionais na variante contratual."""
    keys = (
        "ema_spread_atr",
        "ema20_slope",
        "ema50_slope",
        "rsi_14",
        "macd_hist",
        "macd_hist_delta",
        "adx_14",
        "di_diff_14",
        "atr_14",
        "atr_ratio",
        "bollinger_pct_b",
        "keltner_pct_b",
        "hurst_14",
        "efficiency_ratio",
        "session_zscore",
        "body_atr",
        "clv",
        "streak",
    )
    return "R_10 M1 | " + " | ".join(f"{key}={indicators[key]:.3f}" for key in keys if key in indicators)
