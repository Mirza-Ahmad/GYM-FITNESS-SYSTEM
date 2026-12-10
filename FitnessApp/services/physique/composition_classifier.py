"""Claude-style composition physique tree (FFMI/FMI/WHtR only; no extra ratios)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from models.physique_enums import BmiClass, PhysiqueCategory
from services.physique.composition_thresholds import (
    CompositionThresholds,
    SexThresholds,
    get_composition_thresholds,
)
from services.physique.navy_bfp import estimate_navy_bfp

ADULT_AGE_MIN = 18
KOURI_NFFMI_COEF = 6.1
KOURI_REF_HEIGHT_M = 1.8
# WHO/CDC adult BMI cutoffs (same bands as services.physique.classifier)
BMI_UNDERWEIGHT_MAX = 18.5
BMI_NORMAL_MAX = 25.0
BMI_OVERWEIGHT_MAX = 30.0


def _bmi_class_from_value(bmi: float) -> BmiClass:
    if bmi < BMI_UNDERWEIGHT_MAX:
        return BmiClass.UNDERWEIGHT
    if bmi < BMI_NORMAL_MAX:
        return BmiClass.NORMAL
    if bmi < BMI_OVERWEIGHT_MAX:
        return BmiClass.OVERWEIGHT
    return BmiClass.OBESE

_COMPOSITION_BODY_TYPES = frozenset(
    {
        PhysiqueCategory.SKINNY,
        PhysiqueCategory.LEAN,
        PhysiqueCategory.ATHLETIC,
        PhysiqueCategory.SOFT_MASS,
    }
)


@dataclass
class CompositionClassificationResult:
    ok: bool
    stop_reason: Optional[str] = None
    body_type: Optional[PhysiqueCategory] = None
    bmi: Optional[float] = None
    bmi_class: Optional[BmiClass] = None
    body_fat_percentage: Optional[float] = None
    ffmi: Optional[float] = None
    fmi: Optional[float] = None
    muscle_index: Optional[float] = None
    whtr: Optional[float] = None
    neck_cm: Optional[float] = None
    waist_cm: Optional[float] = None
    hips_cm: Optional[float] = None
    muscle_tier: Optional[str] = None
    supporting_features: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


def _finite_positive(*vals: float) -> bool:
    for v in vals:
        if v is None or not math.isfinite(v) or v <= 0:
            return False
    return True


def _normalize_sex(gender: str) -> Optional[str]:
    g = (gender or "").strip().lower()
    if g in ("male", "m"):
        return "male"
    if g in ("female", "f"):
        return "female"
    return None


def _muscle_index(ffmi: float, height_m: float, sex: str) -> float:
    if sex == "male":
        return float(ffmi + KOURI_NFFMI_COEF * (KOURI_REF_HEIGHT_M - height_m))
    return float(ffmi)


def _decide_body_type(
    *,
    muscle_index: float,
    fmi: float,
    whtr: float,
    t: SexThresholds,
) -> Tuple[PhysiqueCategory, str, List[str]]:
    support: List[str] = []
    if muscle_index >= t.HIGH_MUSCLE:
        tier = "high"
        support.append("muscle_tier_high")
        if fmi <= t.VERY_LOW_FAT and whtr < t.LOW_WHTR:
            support.extend(["very_low_fmi", "low_whtr"])
            return PhysiqueCategory.ATHLETIC, tier, support
        support.append("elevated_fat_or_whtr")
        return PhysiqueCategory.SOFT_MASS, tier, support

    if muscle_index >= t.MEDIUM_MIN:
        tier = "medium"
        support.append("muscle_tier_medium")
        if fmi < t.LEAN_FMI and whtr < t.LEAN_WHTR:
            support.extend(["low_fmi", "low_whtr"])
            return PhysiqueCategory.LEAN, tier, support
        support.append("elevated_fat_or_whtr")
        return PhysiqueCategory.SOFT_MASS, tier, support

    tier = "low"
    support.append("muscle_tier_low")
    if fmi >= t.HIGH_FAT or whtr >= t.HIGH_WHTR:
        support.append("high_fat_or_whtr_skinny_fat")
        return PhysiqueCategory.SOFT_MASS, tier, support
    if muscle_index < t.SKINNY_MUSCLE:
        support.append("very_low_muscle")
        return PhysiqueCategory.SKINNY, tier, support
    if fmi < t.LOW_MUSCLE_LEAN_FMI and whtr < t.LOW_MUSCLE_LEAN_WHTR:
        support.extend(["low_muscle_lean_fmi", "low_muscle_lean_whtr"])
        return PhysiqueCategory.LEAN, tier, support
    support.append("low_muscle_residual_skinny")
    return PhysiqueCategory.SKINNY, tier, support


def classify_composition_physique(
    *,
    height_cm: float,
    weight_kg: float,
    gender: str,
    age: int,
    neck_cm: float,
    waist_cm: float,
    hips_cm: Optional[float] = None,
    thresholds: Optional[CompositionThresholds] = None,
) -> CompositionClassificationResult:
    """Run validation → Navy BFP → FMI/FFMI tree. No shoulder/chest ratios."""
    limitations = [
        "not_a_medical_assessment",
        "bfp_estimated_navy_path_c",
    ]
    sex = _normalize_sex(gender)
    if sex is None:
        return CompositionClassificationResult(
            ok=False,
            stop_reason="unsupported_gender",
            limitations=limitations,
        )
    if age is None or int(age) < ADULT_AGE_MIN:
        return CompositionClassificationResult(
            ok=False,
            stop_reason="adults_only",
            limitations=limitations,
        )
    if not _finite_positive(height_cm, weight_kg, neck_cm, waist_cm):
        return CompositionClassificationResult(
            ok=False,
            stop_reason="insufficient_data",
            limitations=limitations,
        )
    if sex == "female" and not _finite_positive(hips_cm if hips_cm is not None else 0.0):
        return CompositionClassificationResult(
            ok=False,
            stop_reason="insufficient_data",
            limitations=limitations,
        )

    try:
        navy = estimate_navy_bfp(
            sex=sex,
            height_cm=float(height_cm),
            neck_cm=float(neck_cm),
            waist_cm=float(waist_cm),
            hips_cm=float(hips_cm) if hips_cm is not None else None,
        )
    except ValueError as exc:
        reason = str(exc) if str(exc) in {
            "unsupported_gender",
            "insufficient_data",
        } else "insufficient_data"
        return CompositionClassificationResult(
            ok=False,
            stop_reason=reason,
            limitations=limitations,
        )

    bfp = navy.body_fat_percentage
    height_m = float(height_cm) / 100.0
    fat_mass = float(weight_kg) * (bfp / 100.0)
    fat_free = float(weight_kg) - fat_mass
    if fat_free <= 0 or not math.isfinite(fat_mass) or not math.isfinite(fat_free):
        return CompositionClassificationResult(
            ok=False,
            stop_reason="insufficient_data",
            limitations=limitations,
        )

    h2 = height_m * height_m
    fmi = fat_mass / h2
    ffmi = fat_free / h2
    muscle_index = _muscle_index(ffmi, height_m, sex)
    whtr = float(waist_cm) / float(height_cm)
    bmi = float(weight_kg) / h2
    if not all(math.isfinite(x) for x in (fmi, ffmi, muscle_index, whtr, bmi)):
        return CompositionClassificationResult(
            ok=False,
            stop_reason="insufficient_data",
            limitations=limitations,
        )

    cfg = thresholds or get_composition_thresholds()
    if cfg.provisional:
        limitations.append("thresholds_provisional_unvalidated")
    sex_t = cfg.male if sex == "male" else cfg.female

    body_type, tier, support = _decide_body_type(
        muscle_index=muscle_index,
        fmi=fmi,
        whtr=whtr,
        t=sex_t,
    )
    assert body_type in _COMPOSITION_BODY_TYPES

    support = list(support)
    support.append(navy.formula)
    bmi_rounded = round(bmi, 1)
    return CompositionClassificationResult(
        ok=True,
        body_type=body_type,
        bmi=bmi_rounded,
        bmi_class=_bmi_class_from_value(bmi_rounded),
        body_fat_percentage=round(bfp, 2),
        ffmi=round(ffmi, 3),
        fmi=round(fmi, 3),
        muscle_index=round(muscle_index, 3),
        whtr=round(whtr, 4),
        neck_cm=round(float(neck_cm), 2),
        waist_cm=round(float(waist_cm), 2),
        hips_cm=round(float(hips_cm), 2) if hips_cm is not None else None,
        muscle_tier=tier,
        supporting_features=support,
        limitations=limitations,
    )
