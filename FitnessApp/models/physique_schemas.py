from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator, ConfigDict
from models.users import Gender, HeightUnit, WeightUnit
from models.physique_enums import PhysiqueCategory, BmiClass
from models.schemas import (
    HEIGHT_CM_MIN,
    HEIGHT_CM_MAX,
    WEIGHT_KG_MIN,
    WEIGHT_KG_MAX,
    INCH_TO_CM,
    LBS_TO_KG,
)


def _to_weight_kg(weight: float, weight_unit: WeightUnit) -> float:
    if weight_unit == WeightUnit.lbs:
        return weight / LBS_TO_KG
    return weight


class PhysiqueClassifyInput(BaseModel):
    """Normalized height/weight (+ optional waist) for BMI and WHtR."""

    model_config = ConfigDict(extra="forbid")
    height: float
    height_unit: HeightUnit
    current_weight: float
    current_weight_unit: WeightUnit
    gender: Optional[Gender] = None
    waist_cm: Optional[float] = Field(default=None, gt=0)
    height_cm: Optional[float] = None
    current_weight_kg: Optional[float] = None

    @model_validator(mode="after")
    def convert_and_validate_measurements(self):
        if self.height_unit == HeightUnit.inch:
            height_cm = self.height * INCH_TO_CM
        else:
            height_cm = self.height
        current_weight_kg = _to_weight_kg(
            self.current_weight, self.current_weight_unit
        )
        if not (HEIGHT_CM_MIN <= height_cm <= HEIGHT_CM_MAX):
            raise ValueError(
                f"Height must be between {HEIGHT_CM_MIN} and {HEIGHT_CM_MAX} cm "
                f"(or equivalent in inches) after conversion"
            )
        if not (WEIGHT_KG_MIN <= current_weight_kg <= WEIGHT_KG_MAX):
            raise ValueError(
                f"Current weight must be between {WEIGHT_KG_MIN} and {WEIGHT_KG_MAX} kg "
                f"(or equivalent in lbs) after conversion"
            )
        if self.waist_cm is not None and not (40.0 <= self.waist_cm <= 200.0):
            raise ValueError("waist_cm must be between 40 and 200 when provided")
        self.height_cm = round(height_cm, 2)
        self.current_weight_kg = round(current_weight_kg, 2)
        return self

    @property
    def bmi(self) -> float:
        return round(
            self.current_weight_kg / ((self.height_cm / 100.0) ** 2), 1
        )

    @property
    def waist_to_height(self) -> Optional[float]:
        if self.waist_cm is None or self.height_cm is None or self.height_cm <= 0:
            return None
        return round(self.waist_cm / self.height_cm, 3)


class PhysiqueFeaturesSchema(BaseModel):
    waist_to_hip: Optional[float] = None
    abdomen_to_chest_depth: Optional[float] = None
    waist_to_chest_depth: Optional[float] = None
    shoulder_to_waist: Optional[float] = None
    shoulder_to_hip: Optional[float] = None
    abdomen_to_height: Optional[float] = None
    waist_to_height: Optional[float] = None
    waist_source: Optional[str] = None  # "measured" | "estimated"
    waist_cm_estimated: Optional[float] = None


class PhysiqueQualitySchema(BaseModel):
    front_ok: bool
    side_ok: bool
    silhouette_reliable: bool = False
    issues: List[str] = Field(default_factory=list)


class PhysiqueClassifyResponse(BaseModel):
    status: bool = True
    message: str = "Physique classified successfully"
    code: int = 200
    category: PhysiqueCategory
    confidence: float
    bmi: float
    bmi_class: BmiClass
    features: PhysiqueFeaturesSchema
    quality: PhysiqueQualitySchema
    supporting_features: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    llm_summary: Optional[str] = None
    alternative_category: Optional[PhysiqueCategory] = None
    raw_features: Optional[Dict[str, Any]] = None


class CompositionPhysiqueInput(BaseModel):
    """Height/weight/gender/age for composition physique (girths from Path C)."""

    model_config = ConfigDict(extra="forbid")
    height: float
    height_unit: HeightUnit
    current_weight: float
    current_weight_unit: WeightUnit
    gender: Gender
    age: int = Field(..., ge=1, le=120)
    height_cm: Optional[float] = None
    current_weight_kg: Optional[float] = None

    @model_validator(mode="after")
    def convert_and_validate_measurements(self):
        if self.height_unit == HeightUnit.inch:
            height_cm = self.height * INCH_TO_CM
        else:
            height_cm = self.height
        current_weight_kg = _to_weight_kg(
            self.current_weight, self.current_weight_unit
        )
        if not (HEIGHT_CM_MIN <= height_cm <= HEIGHT_CM_MAX):
            raise ValueError(
                f"Height must be between {HEIGHT_CM_MIN} and {HEIGHT_CM_MAX} cm "
                f"(or equivalent in inches) after conversion"
            )
        if not (WEIGHT_KG_MIN <= current_weight_kg <= WEIGHT_KG_MAX):
            raise ValueError(
                f"Current weight must be between {WEIGHT_KG_MIN} and {WEIGHT_KG_MAX} kg "
                f"(or equivalent in lbs) after conversion"
            )
        self.height_cm = round(height_cm, 2)
        self.current_weight_kg = round(current_weight_kg, 2)
        return self


class MeshImagesSchema(BaseModel):
    """Download identifiers for Path C MeshLab viewer assets."""

    mesh_id: str
    mesh_folder_name: str


class CompositionPhysiqueResponse(BaseModel):
    status: bool = True
    message: str = "Composition physique classified successfully"
    code: int = 200
    body_type: PhysiqueCategory
    bmi: float
    bmi_class: BmiClass
    body_fat_percentage: float
    ffmi: float
    fmi: float
    muscle_index: float
    whtr: float
    muscle_tier: str
    neck_cm: float
    waist_cm: float
    hips_cm: Optional[float] = None
    path_c_method: Optional[str] = None
    supporting_features: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    path_c_measurements_cm: Optional[Dict[str, Any]] = None
    path_c_debug_dir: Optional[str] = None
    mesh_images: Optional[MeshImagesSchema] = None
