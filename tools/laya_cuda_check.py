"""Diagnostico CUDA e provas reais de inferencia/backward Laya, sem enviar ordens."""

import argparse
import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_execution import laya_cycle_granularity
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter


def runtime_check(torch) -> dict:
    """Executa multiplicacao real na GPU e confere resultado e sincronizacao."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel; execute make app-cuda-install e confira o driver NVIDIA")
    left = torch.ones((32, 32), device="cuda")
    result = left @ left
    torch.cuda.synchronize()
    if not bool(torch.all(result == 32).item()):
        raise RuntimeError("Calculo CUDA retornou resultado invalido")
    free, total = torch.cuda.mem_get_info()
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "tensor_device": str(result.device),
        "free_gib": round(free / 1024**3, 2),
        "total_gib": round(total / 1024**3, 2),
    }


def sample_bars(period: int = 60, count: int = 250) -> list[Candle]:
    """Gera OHLC deterministico exclusivo do teste, nunca enviado a corretora."""
    bars = []
    for index in range(count):
        epoch = 1764000000 + index * period
        opening = 4800 + index + math.sin(index) * 2
        close = opening + 0.5
        bars.append(
            Candle("R_10", opening, close + 1, opening - 1, close, datetime.fromtimestamp(epoch, tz=UTC), epoch)
        )
    return bars


async def check_laya(settings: dict, torch) -> dict:
    """Comprova forwards do modelo base Laya na GPU sem gravar ou enviar ordens."""
    config = settings.get("laya", {})
    adapter = LayaDecisionAdapter(
        model_id=config.get("model_id", "convaiinnovations/laya"),
        device=config.get("device", "auto"),
        context_candles=config.get("context_candles", 6),
        revision=config.get("model_revision"),
    )
    agent = adapter._ensure_agent()
    forwards = []

    def assert_cuda(_module, args, kwargs):
        """Impede fallback CPU silencioso durante a prova de operacao."""
        tensors = [value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)]
        if not tensors or any(value.device.type != "cuda" for value in tensors):
            raise RuntimeError("Forward Laya fora da GPU")
        forwards.append("cuda")

    hook = agent.model.register_forward_pre_hook(assert_cuda, with_kwargs=True)
    try:
        bars = sample_bars(laya_cycle_granularity(settings), config.get("indicators", {}).get("bars_window", 250))
        indicators = compute_indicators(bars, settings).to_dict()
        decision = await adapter.decide("R_10", bars, indicators, settings)
        return {
            "model_version": decision.model_version,
            "forward_device": forwards[-1],
            "direction": decision.direction.name,
            "probability": decision.probability,
            "latency_ms": round(decision.latency_ms, 2),
            "cuda_forwards": len(forwards),
        }
    finally:
        hook.remove()


def main() -> None:
    """Executa diagnostico solicitado sem importar o executor financeiro."""
    import torch  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("runtime", "laya"), default="laya")
    parser.add_argument("--settings", type=Path, default=Path("config/settings.json"))
    args = parser.parse_args()
    report = runtime_check(torch)
    if args.mode != "runtime":
        report.update(asyncio.run(check_laya(json.loads(args.settings.read_text(encoding="utf-8")), torch)))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
