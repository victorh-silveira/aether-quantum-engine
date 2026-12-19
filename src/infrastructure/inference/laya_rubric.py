"""Rubrica direcional da próxima vela fechada."""

from typing import Any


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
