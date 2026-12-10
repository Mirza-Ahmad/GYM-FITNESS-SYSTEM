"""US Navy / DoD circumference body-fat percentage estimate.

Men (Hodgdon & Beckett style):
  BFP = 86.010 * log10(abdomen_cm - neck_cm) - 70.041 * log10(height_cm) + 36.76

Women:
  BFP = 163.205 * log10(waist_cm + hip_cm - neck_cm)
        - 97.684 * log10(height_cm) - 78.387

Abdomen/waist for men is the navel-level girth (Path C product waist).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class NavyBfpResult:
    body_fat_percentage: float
    formula: str


def estimate_navy_bfp(
    *,
    sex: str,
    height_cm: float,
    neck_cm: float,
    waist_cm: float,
    hips_cm: Optional[float] = None,
) -> NavyBfpResult:
    """Estimate body fat % from Path C girths. Raises ValueError on bad inputs."""
    sex_norm = (sex or "").strip().lower()
    if sex_norm not in ("male", "female"):
        raise ValueError("unsupported_gender")
    if height_cm <= 0 or neck_cm <= 0 or waist_cm <= 0:
        raise ValueError("insufficient_data")
    if not all(math.isfinite(x) for x in (height_cm, neck_cm, waist_cm)):
        raise ValueError("insufficient_data")

    if sex_norm == "male":
        diff = waist_cm - neck_cm
        if diff <= 0:
            raise ValueError("insufficient_data")
        bfp = (
            86.010 * math.log10(diff)
            - 70.041 * math.log10(height_cm)
            + 36.76
        )
        formula = "navy_male_abdomen_neck_height"
    else:
        if hips_cm is None or hips_cm <= 0 or not math.isfinite(hips_cm):
            raise ValueError("insufficient_data")
        diff = waist_cm + hips_cm - neck_cm
        if diff <= 0:
            raise ValueError("insufficient_data")
        bfp = (
            163.205 * math.log10(diff)
            - 97.684 * math.log10(height_cm)
            - 78.387
        )
        formula = "navy_female_waist_hip_neck_height"

    if not math.isfinite(bfp) or bfp <= 0.0 or bfp >= 100.0:
        raise ValueError("insufficient_data")
    return NavyBfpResult(body_fat_percentage=float(bfp), formula=formula)
