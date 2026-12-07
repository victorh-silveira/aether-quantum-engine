"""Dependências imutáveis do replay pareado das rubricas do Laya M5."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType


ANTERIOR = "b51cb70fc8d94916f9c226821d8b2a9d9ce273ae"
V4 = "a1ea5c49b7e9d131deb97e787c6894b2127182c1"
CHECKPOINT = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
ROOT = Path(__file__).resolve().parents[1]
INFERENCE = "src/infrastructure/inference"
SHORT_CRITERIA = {
    "CALL": "Below upper Keltner: close near high, positive CLV, small upper wick, rising EMA5/9 or MACD delta; or oversold rebound in an uptrend.",
    "PUT": "Above lower Keltner: close near low, negative CLV, small lower wick, falling EMA5/9 or MACD delta; or overbought pullback in a downtrend.",
}


@dataclass(frozen=True)
class FrozenSources:
    """Módulos de inferência e configurações efetivas das três variantes."""

    anterior: ModuleType
    v4: ModuleType
    context: ModuleType
    indicators: ModuleType
    policy: ModuleType
    settings: dict
    base_settings: dict
    questions: dict


def git_bytes(*args: str) -> bytes:
    """Lê objetos dos dois commits fixos a partir do repositório local."""
    return subprocess.check_output(["git", *args], cwd=ROOT)  # noqa: S603, S607


def historical_module(folder: Path, name: str) -> ModuleType:
    """Importa a versão anterior de um módulo de inferência em namespace próprio."""
    path = folder / (name + ".py")
    path.write_bytes(git_bytes("show", f"{ANTERIOR}:{INFERENCE}/{name}.py"))
    spec = importlib.util.spec_from_file_location("anterior_" + name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Falha ao importar {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def frozen_sources():
    """Carrega código Git rastreável sem checkout, rede ou alteração da árvore de trabalho."""
    if "src" in sys.modules:
        raise RuntimeError("Inicie o replay em um processo dedicado: python -m tools.laya_paired_inference")
    with TemporaryDirectory(prefix="aether-laya-replay-") as directory:
        root = Path(directory)
        raw = git_bytes("archive", "--format=tar", V4, "src", "config/settings.json")
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(root, filter="data")
        # Apenas o src/ do commit V4 entra no caminho de importação do experimento.
        sys.path.insert(0, directory)
        try:
            v4 = importlib.import_module("src.infrastructure.inference.laya_decision_adapter")
            if not Path(v4.__file__).is_relative_to(root):
                raise RuntimeError("A implementação V4 importada não pertence ao commit congelado")
            anterior = historical_module(root, "laya_decision_adapter")
            anterior.build_technical_narrative = historical_module(root, "laya_narrative").build_technical_narrative
            settings = json.loads((root / "config/settings.json").read_bytes())
            base = copy.deepcopy(settings)
            for guardrail in ("max_keltner_pct_b", "max_low_hurst_body_atr", "max_macro_opposed_streak"):
                base["laya"]["skip_policy"][guardrail] = 0
            short = copy.deepcopy(v4._LAYA_QUESTIONS)
            short["direction"]["criteria"] = SHORT_CRITERIA.copy()
            questions = {"anterior": anterior._LAYA_QUESTIONS, "v4": v4._LAYA_QUESTIONS, "curta": short}
            yield FrozenSources(
                anterior,
                v4,
                importlib.import_module("src.infrastructure.inference.laya_context"),
                importlib.import_module("src.domain.indicators.technical_indicators"),
                importlib.import_module("src.domain.services.laya_skip_policy"),
                settings,
                base,
                questions,
            )
        finally:
            sys.path.remove(directory)
