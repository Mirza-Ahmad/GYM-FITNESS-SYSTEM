"""Load and validate provisional composition physique cutoffs."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

_REQUIRED_KEYS = (
    "HIGH_MUSCLE",
    "MEDIUM_MIN",
    "SKINNY_MUSCLE",
    "VERY_LOW_FAT",
    "LEAN_FMI",
    "HIGH_FAT",
    "LOW_MUSCLE_LEAN_FMI",
    "LOW_WHTR",
    "LEAN_WHTR",
    "HIGH_WHTR",
    "LOW_MUSCLE_LEAN_WHTR",
)

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "composition_thresholds.json",
)


@dataclass(frozen=True)
class SexThresholds:
    HIGH_MUSCLE: float
    MEDIUM_MIN: float
    SKINNY_MUSCLE: float
    VERY_LOW_FAT: float
    LEAN_FMI: float
    HIGH_FAT: float
    LOW_MUSCLE_LEAN_FMI: float
    LOW_WHTR: float
    LEAN_WHTR: float
    HIGH_WHTR: float
    LOW_MUSCLE_LEAN_WHTR: float


@dataclass(frozen=True)
class CompositionThresholds:
    provisional: bool
    male: SexThresholds
    female: SexThresholds
    notes: str = ""


def _as_float_map(raw: Mapping[str, Any], sex: str) -> Dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"thresholds for {sex} must be an object")
    missing = [k for k in _REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"thresholds for {sex} missing keys: {missing}")
    out: Dict[str, float] = {}
    for key in _REQUIRED_KEYS:
        try:
            out[key] = float(raw[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"thresholds.{sex}.{key} must be numeric") from exc
    return out


def _validate_muscle_order(sex: str, t: SexThresholds) -> None:
    if not (t.SKINNY_MUSCLE < t.MEDIUM_MIN < t.HIGH_MUSCLE):
        raise ValueError(
            f"{sex} muscle cutoffs must satisfy "
            "SKINNY_MUSCLE < MEDIUM_MIN < HIGH_MUSCLE "
            f"(got {t.SKINNY_MUSCLE}, {t.MEDIUM_MIN}, {t.HIGH_MUSCLE})"
        )


def _sex_thresholds(raw: Mapping[str, Any], sex: str) -> SexThresholds:
    vals = _as_float_map(raw, sex)
    t = SexThresholds(**vals)
    _validate_muscle_order(sex, t)
    return t


def load_composition_thresholds(
    path: Optional[str] = None,
) -> CompositionThresholds:
    """Load JSON cutoffs; refuse invalid or mis-ordered configs."""
    cfg_path = path or _DEFAULT_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("composition thresholds root must be an object")
    if "male" not in data or "female" not in data:
        raise ValueError("composition thresholds require male and female objects")
    return CompositionThresholds(
        provisional=bool(data.get("provisional", True)),
        male=_sex_thresholds(data["male"], "male"),
        female=_sex_thresholds(data["female"], "female"),
        notes=str(data.get("notes") or ""),
    )


_CACHED: Optional[CompositionThresholds] = None


def get_composition_thresholds(
    path: Optional[str] = None,
    *,
    reload: bool = False,
) -> CompositionThresholds:
    global _CACHED
    if path is not None:
        return load_composition_thresholds(path)
    if _CACHED is None or reload:
        _CACHED = load_composition_thresholds()
    return _CACHED
