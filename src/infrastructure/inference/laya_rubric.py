"""Rubrica direcional da próxima vela fechada."""

from typing import Any

from src.infrastructure.inference.rubric_config import load_rubric_config


__all__ = ["contract_questions", "laya_questions", "load_rubric_config"]


def laya_questions(period_seconds: int, symbol: str = "R_10") -> dict[str, Any]:
    """Monta o alvo na escala das velas que compõem a entrada."""
    timeframe = f"M{period_seconds // 60}"
    return {
        "direction": {
            "type": "choice",
            "instructions": (
                f"Use `analysis` to compare the next {symbol} {timeframe} close with the latest completed close. "
                "Is the next close higher (CALL) or lower (PUT)? Weigh continuation against reversal."
            ),
            "criteria": {
                "CALL": "The next close is higher than the latest close: sustained upward pressure or a confirmed rebound.",
                "PUT": "The next close is lower than the latest close: sustained downward pressure or a confirmed decline.",
            },
        }
    }


def contract_questions(symbol: str = "R_10") -> dict[str, Any]:
    """Compara entrada e saída contratuais, preservando a ordem reversível."""
    return {
        "direction": {
            "type": "choice",
            "instructions": f"Use analysis and recent closed candles to estimate an {symbol} contract entered now. "
            "Relative to the entry tick, is the exit tick after 60 seconds higher (CALL) or lower (PUT)? "
            "Do not target a candle boundary. A tie loses either side.",
            "criteria": {
                "CALL": "The exit tick exceeds the entry tick.",
                "PUT": "The exit tick is below the entry tick.",
            },
        }
    }


def neutral_analysis(indicators: dict[str, float], symbol: str = "R_10") -> str:
    """Expõe medidas sem recomendações direcionais na variante contratual."""
    key_pairs = (
        ("ema_15_50_spread_atr", "ema_spread_atr"),
        ("ema_15_slope_atr", "ema20_slope"),
        ("ema_50_slope_atr", "ema50_slope"),
        ("rsi_10", "rsi_14"),
        ("macd_hist", "macd_hist"),
        ("macd_hist_delta", "macd_hist_delta"),
        ("adx_8", "adx_14"),
        ("di_diff_8", "di_diff_14"),
        ("atr_8", "atr_14"),
        ("atr_ratio", "atr_ratio"),
        ("bollinger_pct_b_16", "bollinger_pct_b"),
        ("keltner_pct_b", "keltner_pct_b"),
        ("hurst_24", "hurst_14"),
        ("efficiency_ratio_8", "efficiency_ratio"),
        ("zscore_36", "session_zscore"),
        ("body_atr", "body_atr"),
        ("clv", "clv"),
        ("streak", "streak"),
    )
    parts: list[str] = []
    for canon, leg in key_pairs:
        if canon in indicators:
            parts.append(f"{canon}={indicators[canon]:.3f}")
        elif leg in indicators:
            parts.append(f"{leg}={indicators[leg]:.3f}")
    return f"{symbol} M1 | " + " | ".join(parts)
