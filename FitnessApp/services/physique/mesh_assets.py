"""Resolve Path C MeshLab OBJ assets under debug_viz/run_* for download."""
from __future__ import annotations
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from typing import List, Optional, Tuple
_HMR2_REPO = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "third_party",
        "Human-Body-Measurements-using-Computer-Vision",
    )
)
_DEBUG_DIR_NAME = "debug_viz"
OBJ_FILENAMES = (
    "07_final_mesh_scaled.obj",
    "08c_measure_loops_scaled.obj",
    "08b_plane_loops_scaled.obj",
    "10_lengths_joints.obj",
)
MESH_MEASUREMENTS_ZIP_NAME = "mesh_measurements.zip"
ALLOWED_FILENAMES = frozenset(OBJ_FILENAMES) | {MESH_MEASUREMENTS_ZIP_NAME}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
class MeshAssetError(Exception):
    """Base error for mesh asset resolution."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

class MeshAssetInvalidError(MeshAssetError):
    """Unsafe or non-whitelisted run_id / filename."""

class MeshAssetNotFoundError(MeshAssetError):
    """Run directory or requested asset missing."""

@dataclass(frozen=True)
class MeshAssetFile:
    """Local file ready for FileResponse (OBJ or temp ZIP)."""
    path: str
    download_name: str
    media_type: str
    cleanup_path: Optional[str] = None

def _run_dir(run_id: str) -> str:
    if not run_id or not _RUN_ID_RE.fullmatch(run_id):
        raise MeshAssetInvalidError(
            "invalid_run_id",
            "Invalid mesh asset",
        )
    if ".." in run_id or "/" in run_id or "\\" in run_id:
        raise MeshAssetInvalidError(
            "invalid_run_id",
            "Invalid mesh asset",
        )
    return os.path.join(_HMR2_REPO, _DEBUG_DIR_NAME, f"run_{run_id}")


def _existing_obj_paths(run_dir: str) -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    for name in OBJ_FILENAMES:
        path = os.path.join(run_dir, name)
        if os.path.isfile(path):
            found.append((name, os.path.abspath(path)))
    return found


def _build_viewer_zip(run_dir: str) -> MeshAssetFile:
    objs = _existing_obj_paths(run_dir)
    if not objs:
        raise MeshAssetNotFoundError(
            "mesh_asset_not_found",
            "Mesh asset not found",
        )
    fd, zip_path = tempfile.mkstemp(prefix="physique_viewer_", suffix=".zip")
    os.close(fd)
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, path in objs:
                zf.write(path, arcname=name)
    except Exception:
        try:
            os.remove(zip_path)
        except OSError:
            pass
        raise
    return MeshAssetFile(
        path=zip_path,
        download_name=MESH_MEASUREMENTS_ZIP_NAME,
        media_type="application/zip",
        cleanup_path=zip_path,
    )


def resolve_mesh_asset(run_id: str, filename: str) -> MeshAssetFile:
    """Resolve a whitelisted OBJ or mesh_measurements.zip under debug_viz/run_{run_id}."""
    if filename not in ALLOWED_FILENAMES:
        raise MeshAssetInvalidError(
            "invalid_filename",
            "Invalid mesh asset",
        )

    run_dir = _run_dir(run_id)
    if not os.path.isdir(run_dir):
        raise MeshAssetNotFoundError(
            "mesh_asset_not_found",
            "Mesh asset not found",
        )

    if filename == MESH_MEASUREMENTS_ZIP_NAME:
        return _build_viewer_zip(run_dir)

    path = os.path.abspath(os.path.join(run_dir, filename))
    # Ensure resolved path stays inside run_dir (defense in depth).
    run_dir_abs = os.path.abspath(run_dir)
    try:
        if os.path.commonpath([run_dir_abs, path]) != run_dir_abs:
            raise MeshAssetInvalidError(
                "invalid_filename",
                "Invalid mesh asset",
            )
    except ValueError as exc:
        raise MeshAssetInvalidError(
            "invalid_filename",
            "Invalid mesh asset",
        ) from exc
    if not os.path.isfile(path):
        raise MeshAssetNotFoundError(
            "mesh_asset_not_found",
            "Mesh asset not found",
        )
    return MeshAssetFile(
        path=path,
        download_name=filename,
        media_type="model/obj",
        cleanup_path=None,
    )