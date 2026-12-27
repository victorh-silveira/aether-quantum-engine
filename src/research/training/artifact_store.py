"""Persistencia e carregamento validado de artefatos de modelos calibrados (Fase 4)."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from src.research.calibration.multiclass_calibrator import TemperatureCalibrator, _softmax


@dataclass(frozen=True, slots=True)
class ModelArtifactManifest:
    """Manifesto imutavel e verificavel do artefato de decisao calibrado."""

    artifact_version: str
    estimator_name: str
    payload_format: str
    payload_sha256: str
    schema_version: str
    feature_version: str
    rubric_version: str
    model_revision: str
    feature_order: tuple[str, ...]
    classes: tuple[int, ...]
    temperature: float
    min_support: int
    train_window: tuple[int, int]
    cal_window: tuple[int, int]
    confirm_window: tuple[int, int]
    metrics: dict[str, Any]
    digest: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        """Serializa campos sem digest para verificacao criptografica."""
        raw = asdict(self)
        raw.pop("digest", None)
        raw["feature_order"] = list(self.feature_order)
        raw["classes"] = list(self.classes)
        raw["train_window"] = list(self.train_window)
        raw["cal_window"] = list(self.cal_window)
        raw["confirm_window"] = list(self.confirm_window)
        return raw


def _compute_artifact_digest(manifest: ModelArtifactManifest) -> str:
    """Calcula digest SHA-256 deterministico do manifesto do artefato."""
    encoded = json.dumps(manifest.canonical_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _align_three_class_probs(probs: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """Alinha probabilidades para as 3 classes canonicas (0=CALL, 1=PUT, 2=EMPATE)."""
    out = np.full((probs.shape[0], 3), 1e-12, dtype=np.float64)
    for col_idx, cls_id in enumerate(classes):
        if int(cls_id) in (0, 1, 2):
            out[:, int(cls_id)] = probs[:, col_idx]
    out /= np.sum(out, axis=1, keepdims=True)
    return out


class LoadedModelArtifact:
    """Artefato validado capaz de reproduzir exatamente as probabilidades calibradas."""

    def __init__(
        self,
        *,
        manifest: ModelArtifactManifest,
        model_params: dict[str, Any] | None,
        estimator: Any | None,
        calibrator: TemperatureCalibrator,
    ) -> None:
        self.manifest = manifest
        self._model_params = model_params
        self._estimator = estimator
        self._calibrator = calibrator

    def predict_raw_proba(self, x: np.ndarray) -> np.ndarray:
        """Calcula probabilidades brutas em 3 classes antes da calibracao."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.manifest.feature_order):
            raise ValueError("Dimensao de features incompativel com feature_order do artefato")
        if self._estimator is not None:
            raw = self._estimator.predict_proba(arr)
            return _align_three_class_probs(np.asarray(raw, dtype=np.float64), self.manifest.classes)
        if self._model_params is None:
            raise ValueError("Parametros do modelo ausentes")
        if self.manifest.estimator_name == "logistic":
            coef = np.asarray(self._model_params["coef"], dtype=np.float64)
            intercept = np.asarray(self._model_params["intercept"], dtype=np.float64)
            logits = arr @ coef.T + intercept
            if logits.shape[1] == 1:
                p1 = 1.0 / (1.0 + np.exp(-logits[:, 0]))
                raw = np.column_stack([1.0 - p1, p1])
            else:
                raw = _softmax(logits)
            return _align_three_class_probs(raw, self.manifest.classes)
        theta = np.asarray(self._model_params["theta"], dtype=np.float64)
        var = np.asarray(self._model_params["var"], dtype=np.float64)
        prior = np.asarray(self._model_params["class_prior"], dtype=np.float64)
        joint_log = []
        for idx in range(len(prior)):
            log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var[idx])) - 0.5 * np.sum(
                ((arr - theta[idx]) ** 2) / var[idx], axis=1
            )
            joint_log.append(np.log(prior[idx]) + log_lik)
        raw = _softmax(np.column_stack(joint_log))
        return _align_three_class_probs(raw, self.manifest.classes)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Retorna probabilidades calibradas em 3 classes com paridade exata."""
        return self._calibrator.transform(self.predict_raw_proba(x))


def save_model_artifact(
    output_dir: Path,
    *,
    estimator: Any,
    estimator_name: str,
    calibrator: TemperatureCalibrator,
    feature_order: Sequence[str],
    metadata: Mapping[str, Any],
) -> tuple[Path, ModelArtifactManifest]:
    """Serializa estimador, calibrador e manifesto com hashes SHA-256."""
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = tuple(int(c) for c in estimator.classes_)
    if estimator_name == "logistic":
        payload_path = output_dir / "payload.json"
        payload_data = {
            "coef": np.asarray(estimator.coef_, dtype=np.float64).tolist(),
            "intercept": np.asarray(estimator.intercept_, dtype=np.float64).tolist(),
        }
        payload_path.write_text(json.dumps(payload_data, sort_keys=True), encoding="utf-8")
        payload_format = "json"
    elif estimator_name == "naive_bayes":
        payload_path = output_dir / "payload.json"
        payload_data = {
            "class_prior": np.asarray(estimator.class_prior_, dtype=np.float64).tolist(),
            "theta": np.asarray(estimator.theta_, dtype=np.float64).tolist(),
            "var": np.asarray(estimator.var_, dtype=np.float64).tolist(),
        }
        payload_path.write_text(json.dumps(payload_data, sort_keys=True), encoding="utf-8")
        payload_format = "json"
    elif estimator_name == "gbm":
        joblib = importlib.import_module("joblib")
        payload_path = output_dir / "payload.joblib"
        joblib.dump(estimator, payload_path)
        payload_format = "joblib"
    else:
        raise ValueError(f"Estimador nao suportado para artefato: {estimator_name}")

    payload_sha256 = sha256(payload_path.read_bytes()).hexdigest()
    base = ModelArtifactManifest(
        artifact_version=str(metadata["artifact_version"]),
        estimator_name=estimator_name,
        payload_format=payload_format,
        payload_sha256=payload_sha256,
        schema_version=str(metadata["schema_version"]),
        feature_version=str(metadata["feature_version"]),
        rubric_version=str(metadata["rubric_version"]),
        model_revision=str(metadata["model_revision"]),
        feature_order=tuple(str(col) for col in feature_order),
        classes=classes,
        temperature=float(calibrator.temperature),
        min_support=int(metadata["min_support"]),
        train_window=(int(metadata["train_window"][0]), int(metadata["train_window"][1])),
        cal_window=(int(metadata["cal_window"][0]), int(metadata["cal_window"][1])),
        confirm_window=(int(metadata["confirm_window"][0]), int(metadata["confirm_window"][1])),
        metrics=dict(metadata.get("metrics") or {}),
    )
    digest = _compute_artifact_digest(base)
    manifest = ModelArtifactManifest(**{**asdict(base), "digest": digest})
    manifest_dict = {**manifest.canonical_payload(), "digest": digest}
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_dict, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path, manifest


def load_model_artifact(
    artifact_dir: Path,
    *,
    expected_feature_version: str,
    expected_schema_version: str,
) -> LoadedModelArtifact:
    """Carrega artefato validando digest, hash do payload, versoes e ordem de features."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("manifest.json ausente no diretorio do artefato")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ModelArtifactManifest(
        artifact_version=str(raw["artifact_version"]),
        estimator_name=str(raw["estimator_name"]),
        payload_format=str(raw["payload_format"]),
        payload_sha256=str(raw["payload_sha256"]),
        schema_version=str(raw["schema_version"]),
        feature_version=str(raw["feature_version"]),
        rubric_version=str(raw["rubric_version"]),
        model_revision=str(raw["model_revision"]),
        feature_order=tuple(raw["feature_order"]),
        classes=tuple(int(c) for c in raw["classes"]),
        temperature=float(raw["temperature"]),
        min_support=int(raw["min_support"]),
        train_window=(int(raw["train_window"][0]), int(raw["train_window"][1])),
        cal_window=(int(raw["cal_window"][0]), int(raw["cal_window"][1])),
        confirm_window=(int(raw["confirm_window"][0]), int(raw["confirm_window"][1])),
        metrics=dict(raw["metrics"]),
        digest=str(raw["digest"]),
    )
    if not manifest.digest or manifest.digest != _compute_artifact_digest(manifest):
        raise ValueError("Digest do manifesto do artefato invalido")
    if manifest.feature_version != expected_feature_version:
        raise ValueError("feature_version do artefato incompativel")
    if manifest.schema_version != expected_schema_version:
        raise ValueError("schema_version do artefato incompativel")

    payload_file = artifact_dir / ("payload.joblib" if manifest.payload_format == "joblib" else "payload.json")
    if not payload_file.is_file():
        raise ValueError("Payload do artefato ausente")
    if sha256(payload_file.read_bytes()).hexdigest() != manifest.payload_sha256:
        raise ValueError("SHA-256 do payload divergente do manifesto")

    calibrator = TemperatureCalibrator(manifest.temperature)
    if manifest.payload_format == "joblib":
        joblib = importlib.import_module("joblib")
        estimator = joblib.load(payload_file)
        return LoadedModelArtifact(manifest=manifest, model_params=None, estimator=estimator, calibrator=calibrator)
    model_params = json.loads(payload_file.read_text(encoding="utf-8"))
    return LoadedModelArtifact(manifest=manifest, model_params=model_params, estimator=None, calibrator=calibrator)
