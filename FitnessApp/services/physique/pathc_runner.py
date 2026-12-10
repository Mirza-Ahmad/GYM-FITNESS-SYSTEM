"""Run Path C via the HMR2 venv (same as CLI inference.py), not FitnessApp myenv.

In-process imports fail because myenv lacks pytorch_lightning/yacs/webdataset/….
This runner shells out to:
  third_party/.../.venv_hmr2/Scripts/python.exe inference.py
  --backend hmr2 --measure_mode canonical_multiview
then reads neck/waist/hips from hmr_last_run.json.

When debug_viz=True, also passes --debug_viz so MeshLab OBJs land under
debug_viz/run_*.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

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
_HMR2_PYTHON = os.path.join(_HMR2_REPO, ".venv_hmr2", "Scripts", "python.exe")
_INFERENCE_PY = os.path.join(_HMR2_REPO, "inference.py")
_LAST_RUN_JSON = os.path.join(_HMR2_REPO, "hmr_last_run.json")
_DEFAULT_DEBUG_DIR_NAME = "debug_viz"

# inference.py always writes repo-root hmr_last_run.json — serialize runs.
_PATHC_LOCK = threading.Lock()

# Match CLI default for shared-beta fit.
_DEFAULT_FIT_STEPS = 80
_DEFAULT_TIMEOUT_SEC = 900

_DEBUG_VIZ_PATH_RE = re.compile(
    r"Wrote debug visualization to\s+(.+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PathCGirths:
    neck_cm: float
    waist_cm: float
    hips_cm: float
    measurements_cm: Dict[str, Any]
    method: str
    debug_dir: Optional[str] = None


class PathCRunnerError(RuntimeError):
    """Path C measurement failed or returned incomplete girths."""


def _require_girth(measurements: Dict[str, Any], key: str) -> float:
    val = measurements.get(key)
    if val is None:
        raise PathCRunnerError(f"path_c_missing_{key.replace(' ', '_')}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise PathCRunnerError(f"path_c_invalid_{key.replace(' ', '_')}") from exc
    if not np.isfinite(out) or out <= 0:
        raise PathCRunnerError(f"path_c_invalid_{key.replace(' ', '_')}")
    return out


def _write_temp_image(directory: str, name: str, image_bytes: bytes) -> str:
    path = os.path.join(directory, name)
    with open(path, "wb") as fh:
        fh.write(image_bytes)
    return path


def build_inference_cmd(
    *,
    python_exe: str,
    front_path: str,
    side_path: str,
    height_cm: float,
    fit_steps: int = _DEFAULT_FIT_STEPS,
    debug_viz: bool = False,
    debug_dir_name: str = _DEFAULT_DEBUG_DIR_NAME,
) -> List[str]:
    """Build the inference.py argv list (testable without running HMR2)."""
    cmd = [
        python_exe,
        _INFERENCE_PY,
        "-i",
        front_path,
        "--side",
        side_path,
        "-ht",
        str(float(height_cm)),
        "--backend",
        "hmr2",
        "--measure_mode",
        "canonical_multiview",
        "--fit_steps",
        str(int(fit_steps)),
    ]
    if debug_viz:
        cmd.extend(["--debug_viz", "--debug_dir", debug_dir_name])
    return cmd


def _parse_debug_dir_from_output(stdout: str, stderr: str) -> Optional[str]:
    text = "\n".join([stdout or "", stderr or ""])
    matches = _DEBUG_VIZ_PATH_RE.findall(text)
    if not matches:
        return None
    candidate = matches[-1].strip().strip('"').strip("'")
    if candidate and os.path.isdir(candidate):
        return os.path.abspath(candidate)
    # Relative path from HMR2 cwd
    joined = os.path.join(_HMR2_REPO, candidate)
    if os.path.isdir(joined):
        return os.path.abspath(joined)
    return os.path.abspath(candidate) if candidate else None


def _newest_run_dir(debug_root: str, min_mtime: float) -> Optional[str]:
    if not os.path.isdir(debug_root):
        return None
    best_path = None
    best_mtime = -1.0
    for name in os.listdir(debug_root):
        if not name.startswith("run_"):
            continue
        path = os.path.join(debug_root, name)
        if not os.path.isdir(path):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if mtime + 1.0 < min_mtime:
            # Allow 1s clock skew; skip clearly older runs
            continue
        if mtime >= best_mtime:
            best_mtime = mtime
            best_path = path
    return os.path.abspath(best_path) if best_path else None


def resolve_debug_run_dir(
    *,
    stdout: str,
    stderr: str,
    started_at: float,
    debug_dir_name: str = _DEFAULT_DEBUG_DIR_NAME,
) -> Optional[str]:
    """Prefer stdout path; fall back to newest debug_viz/run_* after start."""
    parsed = _parse_debug_dir_from_output(stdout, stderr)
    if parsed and os.path.isdir(parsed):
        return parsed
    debug_root = os.path.join(_HMR2_REPO, debug_dir_name)
    return _newest_run_dir(debug_root, min_mtime=started_at)


def _parse_last_run(path: str, debug_dir: Optional[str] = None) -> PathCGirths:
    if not os.path.isfile(path):
        raise PathCRunnerError("path_c_missing_hmr_last_run_json")
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise PathCRunnerError("path_c_invalid_measurements")
    measurements = payload.get("measurements_cm") or payload.get("raw_cm") or {}
    if not isinstance(measurements, dict):
        raise PathCRunnerError("path_c_invalid_measurements")
    return PathCGirths(
        neck_cm=_require_girth(measurements, "neck"),
        waist_cm=_require_girth(measurements, "waist"),
        hips_cm=_require_girth(measurements, "hips"),
        measurements_cm=dict(measurements),
        method=str(payload.get("method") or "mesh_slice_hmr2_canon_mv"),
        debug_dir=debug_dir,
    )


def run_path_c_girths(
    *,
    front_bytes: bytes,
    side_bytes: bytes,
    height_cm: float,
    fit_steps: int = _DEFAULT_FIT_STEPS,
    timeout_sec: int = _DEFAULT_TIMEOUT_SEC,
    hmr2_python: Optional[str] = None,
    debug_viz: bool = False,
    debug_dir_name: str = _DEFAULT_DEBUG_DIR_NAME,
) -> PathCGirths:
    """Predict Path C neck / at-navel waist / hips using .venv_hmr2 inference."""
    if height_cm <= 0:
        raise PathCRunnerError("invalid_height")
    if not front_bytes or not side_bytes:
        raise PathCRunnerError("insufficient_data")

    python_exe = hmr2_python or _HMR2_PYTHON
    if not os.path.isfile(python_exe):
        raise PathCRunnerError(
            f"hmr2_venv_python_missing: {python_exe}"
        )
    if not os.path.isfile(_INFERENCE_PY):
        raise PathCRunnerError(f"inference_py_missing: {_INFERENCE_PY}")

    with tempfile.TemporaryDirectory(prefix="pathc_") as tmp:
        front_path = _write_temp_image(tmp, "front.jpg", front_bytes)
        side_path = _write_temp_image(tmp, "side.jpg", side_bytes)
        cmd = build_inference_cmd(
            python_exe=python_exe,
            front_path=front_path,
            side_path=side_path,
            height_cm=float(height_cm),
            fit_steps=int(fit_steps),
            debug_viz=bool(debug_viz),
            debug_dir_name=debug_dir_name,
        )

        with _PATHC_LOCK:
            started_at = time.time()
            try:
                completed = subprocess.run(
                    cmd,
                    cwd=_HMR2_REPO,
                    capture_output=True,
                    text=True,
                    timeout=int(timeout_sec),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise PathCRunnerError(
                    f"path_c_timeout_after_{timeout_sec}s"
                ) from exc
            except OSError as exc:
                raise PathCRunnerError(f"path_c_failed: {exc}") from exc

            if completed.returncode != 0:
                err = (completed.stderr or completed.stdout or "").strip()
                if len(err) > 800:
                    err = err[-800:]
                raise PathCRunnerError(
                    f"path_c_failed_exit_{completed.returncode}: {err or 'no_output'}"
                )

            debug_dir = None
            if debug_viz:
                debug_dir = resolve_debug_run_dir(
                    stdout=completed.stdout or "",
                    stderr=completed.stderr or "",
                    started_at=started_at,
                    debug_dir_name=debug_dir_name,
                )

            # Snapshot immediately under the lock so concurrent calls cannot
            # overwrite before we parse.
            snapshot = os.path.join(tmp, "hmr_last_run_snapshot.json")
            if not os.path.isfile(_LAST_RUN_JSON):
                raise PathCRunnerError("path_c_missing_hmr_last_run_json")
            with open(_LAST_RUN_JSON, "rb") as src, open(snapshot, "wb") as dst:
                dst.write(src.read())

        return _parse_last_run(snapshot, debug_dir=debug_dir)
