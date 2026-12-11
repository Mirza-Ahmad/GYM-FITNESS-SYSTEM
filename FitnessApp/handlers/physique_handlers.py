import os
from typing import Optional
from fastapi import Depends, File, Form, UploadFile, status, HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from auth.dependencies import get_current_user
from models.database import get_db
from models.users import User, Gender, HeightUnit, WeightUnit
from models.physique_schemas import (
    CompositionPhysiqueInput,
    CompositionPhysiqueResponse,
    MeshImagesSchema,
    # DISABLED: legacy MediaPipe classify-physique only
    # PhysiqueClassifyInput,
    # PhysiqueClassifyResponse,
    # PhysiqueFeaturesSchema,
    # PhysiqueQualitySchema,
)
from utils.file_handler import read_required_image_bytes
# DISABLED: not part of HMR2 canonical_multiview composition product path
# from services.physique.features import extract_physique_features
# from services.physique.classifier import classify_physique
# from services.physique.llm_enrich import PhysiqueLLMEnricher
# from services.physique.pose_gates import collect_hard_pose_errors
from services.physique.composition_classifier import classify_composition_physique
from services.physique.pathc_runner import PathCRunnerError, run_path_c_girths
from services.physique.mesh_assets import (
    MeshAssetInvalidError,
    MeshAssetNotFoundError,
    resolve_mesh_asset,
)
# DISABLED: legacy MediaPipe classify-physique helpers
# _enricher: Optional[PhysiqueLLMEnricher] = None
POSE_GUIDE_FRONT_URL = "/uploads/physique_guides/front_pose_guide.png"
POSE_GUIDE_SIDE_URL = "/uploads/physique_guides/side_pose_guide.png"
_MESH_FOLDER_NAME = "mesh_measurements.zip"


def _mesh_images_from_debug_dir(debug_dir: Optional[str]) -> Optional[MeshImagesSchema]:
    """Parse debug_viz/run_{mesh_id} into mesh_images for the client."""
    if not debug_dir:
        return None
    base = os.path.basename(os.path.normpath(debug_dir))
    if not base.startswith("run_") or len(base) <= 4:
        return None
    mesh_id = base[4:]
    if not mesh_id:
        return None
    return MeshImagesSchema(
        mesh_id=mesh_id,
        mesh_folder_name=_MESH_FOLDER_NAME,
    )

# DISABLED: not part of HMR2 canonical_multiview composition product path
async def get_physique_pose_guides():
    """DISABLED: legacy pose guides for MediaPipe classify-physique."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "status": False,
            "code": 501,
            "message": (
                "DISABLED: /physique-pose-guides is not part of the "
                "classify-physique-composition product path"
            ),
        },
    )
    # return {
    #     "status": True,
    #     "code": 200,
    #     "front_guide_url": POSE_GUIDE_FRONT_URL,
    #     "side_guide_url": POSE_GUIDE_SIDE_URL,
    #     "front_instructions": (
    #         "Face the camera, full body in frame, arms hanging slightly away "
    #         "from the torso (small gap at the waist)."
    #     ),
    #     "side_instructions": (
    #         "Stand in true profile, full body in frame, arms held forward "
    #         "so they do not cover the torso."
    #     ),
    # }


# DISABLED: not part of HMR2 canonical_multiview composition product path
async def classify_physique_handler(
    front_image: UploadFile = File(...),
    side_image: UploadFile = File(...),
    height: float = Form(...),
    height_unit: HeightUnit = Form(...),
    current_weight: float = Form(...),
    current_weight_unit: WeightUnit = Form(...),
    gender: Optional[Gender] = Form(default=None),
    waist_cm: Optional[float] = Form(default=None),
    include_debug: bool = Form(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """DISABLED: legacy MediaPipe /classify-physique endpoint."""
    del (
        front_image,
        side_image,
        height,
        height_unit,
        current_weight,
        current_weight_unit,
        gender,
        waist_cm,
        include_debug,
        current_user,
        db,
    )
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "status": False,
            "code": 501,
            "message": (
                "DISABLED: /classify-physique (MediaPipe) is not part of the "
                "product path. Use POST /api/v1/classify-physique-composition."
            ),
        },
    )
# END DISABLED
# Original MediaPipe classify_physique_handler body retained in git history /
# prior revisions; re-enable imports above to restore.


def _composition_validation_http(errors):
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={
            "status": False,
            "code": 422,
            "message": "Validation failed",
            "errors": errors,
        },
    )


async def classify_physique_composition_handler(
    front_image: UploadFile = File(...),
    side_image: UploadFile = File(...),
    height: float = Form(...),
    height_unit: HeightUnit = Form(...),
    current_weight: float = Form(...),
    current_weight_unit: WeightUnit = Form(...),
    gender: Gender = Form(...),
    age: int = Form(...),
    include_debug: bool = Form(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Path C girths + Navy BFP + composition tree (no extra proportion ratios)."""
    del current_user, db

    try:
        data = CompositionPhysiqueInput(
            height=height,
            height_unit=height_unit,
            current_weight=current_weight,
            current_weight_unit=current_weight_unit,
            gender=gender,
            age=age,
        )
    except ValidationError as e:
        errors = []
        for err in e.errors():
            field = err["loc"][-1] if err["loc"] else "unknown"
            message = err["msg"].replace("Value error, ", "")
            errors.append({"field": str(field), "message": message})
        _composition_validation_http(errors)

    front_bytes = await read_required_image_bytes(front_image, "front_image")
    side_bytes = await read_required_image_bytes(side_image, "side_image")

    try:
        girths = run_path_c_girths(
            front_bytes=front_bytes,
            side_bytes=side_bytes,
            height_cm=float(data.height_cm),
            debug_viz=bool(include_debug),
        )
    except PathCRunnerError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": False,
                "code": 422,
                "message": "Path C measurements unavailable",
                "errors": [
                    {
                        "field": "images",
                        "message": str(exc),
                    }
                ],
                "stop_reason": "insufficient_data",
            },
        ) from exc

    result = classify_composition_physique(
        height_cm=float(data.height_cm),
        weight_kg=float(data.current_weight_kg),
        gender=gender.value,
        age=int(data.age),
        neck_cm=girths.neck_cm,
        waist_cm=girths.waist_cm,
        hips_cm=girths.hips_cm,
    )
    if not result.ok:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "status": False,
                "code": 422,
                "message": "Composition physique could not be classified",
                "stop_reason": result.stop_reason,
                "errors": [
                    {
                        "field": "inputs",
                        "message": result.stop_reason or "insufficient_data",
                    }
                ],
                "limitations": result.limitations,
            },
        )

    return CompositionPhysiqueResponse(
        status=True,
        message="Composition physique classified successfully",
        code=200,
        body_type=result.body_type,
        bmi=result.bmi,
        bmi_class=result.bmi_class,
        body_fat_percentage=result.body_fat_percentage,
        ffmi=result.ffmi,
        fmi=result.fmi,
        muscle_index=result.muscle_index,
        whtr=result.whtr,
        muscle_tier=result.muscle_tier,
        neck_cm=result.neck_cm,
        waist_cm=result.waist_cm,
        hips_cm=result.hips_cm,
        path_c_method=girths.method,
        supporting_features=result.supporting_features,
        limitations=result.limitations,
        path_c_measurements_cm=(
            girths.measurements_cm if include_debug else None
        ),
        path_c_debug_dir=(girths.debug_dir if include_debug else None),
        mesh_images=(
            _mesh_images_from_debug_dir(girths.debug_dir)
            if include_debug
            else None
        ),
    )

def download_physique_mesh_handler(
    mesh_id: str,
    mesh_folder_name: str,
    current_user: User = Depends(get_current_user),
):
    """Stream a Path C MeshLab OBJ (or mesh_measurements.zip) from debug_viz/run_{mesh_id}."""
    del current_user
    try:
        asset = resolve_mesh_asset(mesh_id, mesh_folder_name)
    except MeshAssetInvalidError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "status": False,
                "code": 400,
                "message": "Invalid mesh asset",
                "errors": [
                    {
                        "field": (
                            "mesh_folder_name"
                            if exc.code == "invalid_filename"
                            else "mesh_id"
                        ),
                        "message": exc.code,
                    }
                ],
            },
        ) from exc
    except MeshAssetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "status": False,
                "code": 404,
                "message": "Mesh asset not found",
                "errors": [
                    {
                        "field": "mesh_id",
                        "message": exc.code,
                    }
                ],
            },
        ) from exc

    background = None
    if asset.cleanup_path:

        def _cleanup(path: str = asset.cleanup_path) -> None:
            try:
                os.remove(path)
            except OSError:
                pass

        background = BackgroundTask(_cleanup)

    return FileResponse(
        path=asset.path,
        media_type=asset.media_type,
        filename=asset.download_name,
        background=background,
    )
