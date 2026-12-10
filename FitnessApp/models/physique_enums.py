import enum
class PhysiqueCategory(str, enum.Enum):
    SKINNY = "skinny"
    LEAN = "lean"
    ATHLETIC = "athletic"
    SOFT_MASS = "soft_mass"
    OVERWEIGHT = "overweight"
    OBESE = "obese"
    INCONCLUSIVE = "inconclusive"

class BmiClass(str, enum.Enum):
    UNDERWEIGHT = "underweight"
    NORMAL = "normal"
    OVERWEIGHT = "overweight"
    OBESE = "obese"