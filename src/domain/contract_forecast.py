"""Previsão M1 em sombra com validação temporal e faixas por direção."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from statistics import fmean, pstdev

from src.domain.m1_shadow_models import Features, Forecast, Probability, _logistic, fit_models


type Sample = tuple[int, Features, int]
type Bin = tuple[int, int]


def contract_features(
    call: float,
    put: float,
    indicators: dict[str, float],
    close: float,
    spot: float,
    delay: float,
    ticks: Sequence[tuple[int, float]],
    as_of: int,
) -> Features:
    """Extrai variáveis causais dos últimos ticks disponíveis na decisão."""
    atr = indicators["atr_8"] if "atr_8" in indicators else indicators.get("atr_14", 0.0)
    recent = [(t, p) for t, p in ticks if t <= as_of][-8:]
    if not atr > 0 or len(recent) < 2 or any(a[0] >= b[0] for a, b in zip(recent, recent[1:], strict=False)):
        raise ValueError("ATR ou sequência de ticks inválida")
    speeds = [(b[1] - a[1]) / (b[0] - a[0]) / atr for a, b in zip(recent, recent[1:], strict=False)]
    key_pairs = (
        ("ema_15_50_spread_atr", "ema_spread_atr"),
        ("ema_15_slope_atr", "ema20_slope"),
        ("rsi_10", "rsi_14"),
        ("macd_hist_delta", "macd_hist_delta"),
        ("di_diff_8", "di_diff_14"),
        ("adx_8", "adx_14"),
        ("atr_ratio", "atr_ratio"),
        ("bollinger_pct_b_16", "bollinger_pct_b"),
        ("efficiency_ratio_8", "efficiency_ratio"),
        ("body_atr", "body_atr"),
        ("clv", "clv"),
        ("streak", "streak"),
    )
    features = (
        call,
        put,
        indicators.get("order_gap", 0.0),
        (spot - close) / atr,
        delay,
        (recent[-1][1] - recent[0][1]) / atr,
        speeds[-1],
        speeds[-1] - speeds[0],
        pstdev(speeds),
        fmean((v > 0) - (v < 0) for v in speeds),
        *(indicators.get(canon, indicators.get(leg, 0.0)) for canon, leg in key_pairs),
    )
    if not all(map(isfinite, features)):
        raise ValueError("Atributos não finitos")
    return features


def _bucket(side: int, probability: float) -> Bin:
    """Separa faixas de cinco pontos percentuais de cada lado."""
    return side, min(19, floor(20 * probability))


def _wilson(rows: list[tuple[int, bool]]) -> float:
    """Limite inferior de Wilson de 95% para diagnóstico em sombra."""
    n = len(rows)
    if n < 200 or len({day for day, _ in rows}) < 14:
        return 0.0
    p = fmean(hit for _, hit in rows)
    z = 1.959963984540054
    return max(0.0, (p + z * z / (2 * n) - z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / (1 + z * z / n))


@dataclass(frozen=True, slots=True)
class ContractModel:
    """Preditor congelado com Brier por lado e suporte exclusivamente simulado."""

    predict: Callable[[Features], Forecast]
    metrics: dict[str, Probability]
    limits: dict[Bin, float]

    def __call__(self, x: Features) -> Forecast:
        """Aplica os limites da validação a cada lado da regressão logística."""
        result = self.predict(x)
        call, put = result["logistic_l2"]
        result["lower"] = self.limits.get(_bucket(0, call), 0.0), self.limits.get(_bucket(1, put), 0.0)
        return result


def fit_contract(history: Sequence[Sample], boundary: int) -> ContractModel:
    """Treina nos primeiros 50% e mede suporte na cauda já liquidada."""
    if len(history) < 2 or any(a[0] >= b[0] for a, b in zip(history, history[1:], strict=False)):
        raise ValueError("Histórico insuficiente ou fora de ordem")
    if history[-1][0] + 60 >= boundary or any(y not in (-1, 0, 1) for _, _, y in history):
        raise ValueError("Liquidação indisponível ou inválida")
    split = len(history) // 2
    train = [(t, x, y) for t, x, y in history[:split] if t + 60 < history[split][0]]
    if not train:
        raise ValueError("Histórico insuficiente após purga")
    stats = [(fmean(c), pstdev(c) or 1.0) for c in zip(*(x[2:] for _, x, _ in train), strict=True)]

    def normalize(x: Features) -> Features:
        """Utiliza exclusivamente a escala observada no treino."""
        return (*x[:2], *((v - m) / s for v, (m, s) in zip(x[2:], stats, strict=True)))

    data = [(normalize(x), y) for _, x, y in train]
    models = fit_models(data, [t // 86400 for t, _, _ in train])
    baseline = _logistic([(x[3:], y) for x, y in data])

    def predict(x: Features) -> Forecast:
        """Compara regressão completa, controles e escores brutos."""
        row = normalize(x)
        return {**models(row), "no_laya": baseline(row[3:]), "laya": (x[0], x[1])}

    errors: dict[str, list[Probability]] = defaultdict(list)
    bins: dict[Bin, list[tuple[int, bool]]] = defaultdict(list)
    for t, x, y in history[split:]:
        forecasts = predict(x)
        for name, (call, put) in forecasts.items():
            errors[name].append(((call - (y == 1)) ** 2, (put - (y == -1)) ** 2))
        for side, p in enumerate(forecasts["logistic_l2"]):
            bins[_bucket(side, p)].append((t // 86400, y == (1, -1)[side]))
    metrics = {name: (fmean(x for x, _ in pairs), fmean(y for _, y in pairs)) for name, pairs in errors.items()}
    return ContractModel(predict, metrics, {key: _wilson(rows) for key, rows in bins.items()})
