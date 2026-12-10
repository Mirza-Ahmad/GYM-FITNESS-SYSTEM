"""SMPL mesh measurements: plane-slice girths + landmark/joint lengths.
No hardcoded fudge factors. Optional OLS calibration from data/hmr_calibration.json.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import json
import os
import numpy as np
from scipy.spatial import ConvexHull
_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LANDMARKS = os.path.join(_REPO_DIR, "data", "smpl_slice_landmarks.json")
_DEFAULT_CALIBRATION = os.path.join(_REPO_DIR, "data", "hmr_calibration.json")
_DEFAULT_FACES = os.path.join(_REPO_DIR, "src", "tf_smpl", "smpl_faces.npy")
# COCO+ joint order used by HMR (see src/tf_smpl/smpl.py joint_type=cocoplus).
_J_R_WRIST = 6
_J_R_ELBOW = 7
_J_R_SHOULDER = 8
_J_L_SHOULDER = 9
_J_L_ELBOW = 10
_J_L_WRIST = 11
GIRTH_KEYS = (
    "waist",
    "belly",
    "chest",
    "wrist",
    "neck",
    "thigh",
    "hips",
    "ankle",
)
LENGTH_KEYS = ("height", "arm length", "shoulder width")
ALL_KEYS = (
    "height",
    "waist",
    "waist_apparel",
    "belly",
    "chest",
    "wrist",
    "neck",
    "arm length",
    "thigh",
    "shoulder width",
    "hips",
    "ankle",
)
def _axis_index(axis):
    """Map landmark axis name/index to 0/1/2."""
    if isinstance(axis, (int, np.integer)):
        return int(axis)
    if axis is None:
        return 1
    key = str(axis).strip().lower()
    if key in ("0", "x"):
        return 0
    if key in ("1", "y"):
        return 1
    if key in ("2", "z"):
        return 2
    raise ValueError("Unknown landmark axis: %r" % (axis,))

def load_landmarks(path=None):
    path = path or _DEFAULT_LANDMARKS
    with open(path, "r") as fh:
        return json.load(fh)

def load_faces(path=None):
    path = path or _DEFAULT_FACES
    return np.load(path)

def load_calibration(path=None):
    path = path or _DEFAULT_CALIBRATION
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as fh:
            data = json.load(fh)
    except (IOError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    return data

def mesh_height_extent(vertices, axis=1):
    verts = np.asarray(vertices, dtype=np.float64)
    col = verts[:, int(axis)]
    return float(col.max() - col.min()), float(col.min()), float(col.max())

def scale_to_height(vertices, height_cm, axis=1, joints3d=None):
    """Uniformly scale mesh so vertical extent equals height_cm (meters internally)."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    extent, _, _ = mesh_height_extent(verts, axis=axis)
    if extent <= 1e-8:
        raise ValueError("Degenerate mesh height extent")
    target_m = float(height_cm) / 100.0
    scale = target_m / extent
    verts *= scale
    joints = None
    if joints3d is not None:
        joints = np.asarray(joints3d, dtype=np.float64).copy() * scale
    return verts, joints, float(scale)

def _hull_perimeter_2d(pts2):
    pts2 = np.asarray(pts2, dtype=np.float64)
    if pts2.shape[0] < 3:
        return None
    # Degenerate flat set
    if np.linalg.matrix_rank(pts2 - pts2.mean(axis=0), tol=1e-8) < 2:
        return None
    try:
        hull = ConvexHull(pts2)
    except Exception:
        return None
    peri = 0.0
    for simplex in hull.simplices:
        peri += float(np.linalg.norm(pts2[simplex[0]] - pts2[simplex[1]]))
    return peri

def girth_at_height(vertices, height, axis=1, band_m=0.008, center_xz=None, max_radius=None):
    """Axis-band ConvexHull perimeter in mesh units (meters).
    If ``center_xz`` / ``max_radius`` are set, only band vertices inside that
    torso cylinder are used (avoids arms inflating waist/chest hulls).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    axis = int(axis)
    band = float(band_m)
    mask = np.abs(verts[:, axis] - float(height)) <= band
    band_pts = verts[mask]
    if band_pts.shape[0] < 3:
        mask = np.abs(verts[:, axis] - float(height)) <= max(band * 2.5, 0.015)
        band_pts = verts[mask]
    if band_pts.shape[0] < 3:
        return None
    other = [i for i in range(3) if i != axis]
    if center_xz is not None and max_radius is not None and max_radius > 0:
        pts2 = band_pts[:, other]
        dist = np.linalg.norm(pts2 - np.asarray(center_xz, dtype=np.float64), axis=1)
        keep = dist <= float(max_radius)
        band_pts = band_pts[keep]
        if band_pts.shape[0] < 3:
            return None
    peri = _hull_perimeter_2d(band_pts[:, other])
    if peri is None:
        return None
    return float(peri)

def landmark_plane_height(vertices, vertex_ids, axis=1):
    verts = np.asarray(vertices, dtype=np.float64)
    ids = [int(i) for i in vertex_ids if 0 <= int(i) < verts.shape[0]]
    if not ids:
        raise ValueError("No valid landmark vertex ids")
    return float(np.mean(verts[ids, int(axis)]))

def girth_from_landmark_ring(vertices, vertex_ids, axis=1, band_m=0.008):
    """Girth from landmark ring: prefer ring ConvexHull; else torso-clipped band."""
    verts = np.asarray(vertices, dtype=np.float64)
    axis = int(axis)
    ids = [int(i) for i in vertex_ids if 0 <= int(i) < verts.shape[0]]
    if len(ids) < 3:
        return None
    ring = verts[ids]
    other = [i for i in range(3) if i != axis]
    peri = _hull_perimeter_2d(ring[:, other])
    if peri is not None and peri > 0:
        return float(peri)
    # Fallback: band at mean landmark height, clipped to ring radius.
    h = float(np.mean(ring[:, axis]))
    center = np.mean(ring[:, other], axis=0)
    radii = np.linalg.norm(ring[:, other] - center, axis=1)
    max_r = float(radii.max() * 1.35) if radii.size else None
    return girth_at_height(
        verts, h, axis=axis, band_m=band_m, center_xz=center, max_radius=max_r
    )

def _joint_dist(joints, i, j):
    return float(np.linalg.norm(joints[i] - joints[j]))

def shoulder_width_from_landmarks(vertices_scaled, landmarks, axis=1):
    """Biacromial-style width: distance between leftmost/rightmost shoulder verts."""
    spec = landmarks.get("shoulder_width") or landmarks.get("shoulder width")
    if not spec or "vertex_ids" not in spec:
        return None
    verts = np.asarray(vertices_scaled, dtype=np.float64)
    ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts.shape[0]]
    if len(ids) < 2:
        return None
    pts = verts[ids]
    other = [i for i in range(3) if i != int(axis)]
    # Prefer horizontal left-right using the first horizontal axis (x).
    x_idx = other[0]
    i_left = int(np.argmin(pts[:, x_idx]))
    i_right = int(np.argmax(pts[:, x_idx]))
    return float(np.linalg.norm(pts[i_left] - pts[i_right]) * 100.0)

def measure_lengths_cm(joints3d_scaled, height_cm, vertices_scaled=None, landmarks=None):
    """Linear measures in cm from scaled COCO+ joints3d (+ optional shoulder landmarks)."""
    out = {"height": float(height_cm)}
    out["shoulder width"] = None
    out["arm length"] = None
    if landmarks is not None and vertices_scaled is not None:
        axis = _axis_index(landmarks.get("axis", 1))
        out["shoulder width"] = shoulder_width_from_landmarks(
            vertices_scaled, landmarks, axis=axis
        )
    if joints3d_scaled is None or len(joints3d_scaled) < 12:
        return out
    j = np.asarray(joints3d_scaled, dtype=np.float64)
    if out["shoulder width"] is None:
        out["shoulder width"] = float(
            _joint_dist(j, _J_L_SHOULDER, _J_R_SHOULDER) * 100.0
        )
    arm_r = (
        _joint_dist(j, _J_R_SHOULDER, _J_R_ELBOW)
        + _joint_dist(j, _J_R_ELBOW, _J_R_WRIST)
    ) * 100.0
    arm_l = (
        _joint_dist(j, _J_L_SHOULDER, _J_L_ELBOW)
        + _joint_dist(j, _J_L_ELBOW, _J_L_WRIST)
    ) * 100.0
    out["arm length"] = float(0.5 * (arm_r + arm_l))
    return out

def measure_girths_cm(vertices_scaled, landmarks=None):
    """Girths in cm via landmark-ring plane slices (ConvexHull)."""
    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    band_m = float(landmarks.get("band_m", 0.008))
    out = {}
    for key in GIRTH_KEYS:
        spec = landmarks.get(key)
        if not spec or "vertex_ids" not in spec:
            out[key] = None
            continue
        peri_m = girth_from_landmark_ring(
            vertices_scaled, spec["vertex_ids"], axis=axis, band_m=band_m
        )
        out[key] = None if peri_m is None else float(peri_m * 100.0)
    return out

def apply_calibration(raw_cm, calibration=None, calibration_path=None):
    """Apply tape ≈ a * pred + b per metric when enabled."""
    cal = calibration
    if cal is None:
        cal = load_calibration(calibration_path)
    calibrated = dict(raw_cm)
    meta = {"enabled": False, "applied": {}}
    if not cal or not cal.get("enabled"):
        return calibrated, meta
    meta["enabled"] = True
    metrics = cal.get("metrics") or {}
    for key, val in list(calibrated.items()):
        if val is None:
            continue
        spec = metrics.get(key)
        if not isinstance(spec, dict):
            continue
        try:
            a = float(spec["a"])
            b = float(spec["b"])
        except (KeyError, TypeError, ValueError):
            continue
        new_val = a * float(val) + b
        if not np.isfinite(new_val) or new_val <= 0:
            continue
        calibrated[key] = float(new_val)
        meta["applied"][key] = {"a": a, "b": b}
    return calibrated, meta

# DISABLED: not part of HMR2 canonical_multiview product path (measure_all posed_legacy)
if False:
    def measure_all(
        vertices,
        height_cm,
        joints3d=None,
        landmarks_path=None,
        calibration_path=None,
        faces=None,
    ):
        """Return raw + calibrated measurements in cm.
        ``faces`` is accepted for API compatibility; girths use vertex bands only.
        """
        del faces  # unused; kept for callers that load smpl faces
        landmarks = load_landmarks(landmarks_path)
        axis = _axis_index(landmarks.get("axis", 1))
        verts_s, joints_s, scale = scale_to_height(
            vertices, height_cm, axis=axis, joints3d=joints3d
        )
        raw = {}
        raw.update(
            measure_lengths_cm(
                joints_s, height_cm, vertices_scaled=verts_s, landmarks=landmarks
            )
        )
        raw.update(measure_girths_cm(verts_s, landmarks=landmarks))
        # Ensure key order
        ordered_raw = {k: raw.get(k) for k in ALL_KEYS}
        calibrated, cal_meta = apply_calibration(
            ordered_raw, calibration_path=calibration_path
        )
        return {
            "method": "mesh_slice",
            "height_cm": float(height_cm),
            "scale": scale,
            "raw_cm": ordered_raw,
            "measurements_cm": calibrated,
            "calibration": cal_meta,
            "vertices_scaled": verts_s,
            "joints_scaled": joints_s,
        }


# END DISABLED

def _torso_center_xz(verts_scaled, joints_scaled, axis=1):
    """Body-axis (x,z) for torso loop selection on a horizontal slice."""
    other = [i for i in range(3) if i != int(axis)]
    if joints_scaled is not None:
        j = np.asarray(joints_scaled, dtype=np.float64)
        # Mid-hip style: average L/R hip if present (COCO+ has no explicit hip;
        # use pelvis-ish root at index 0 when available, else vertex centroid).
        if j.shape[0] > 0:
            return (float(j[0, other[0]]), float(j[0, other[1]]))
    c = np.mean(np.asarray(verts_scaled, dtype=np.float64)[:, other], axis=0)
    return (float(c[0]), float(c[1]))


# Torso girths use body-axis containment; limb girths use nearest loop to ring.
_TORSO_GIRTH_KEYS = ("waist", "belly", "chest", "neck", "hips")
_LIMB_GIRTH_KEYS = ("wrist", "thigh", "ankle")


def measure_girths_canonical_cm(verts_scaled, faces, landmarks=None, joints_scaled=None):
    """Girths via true horizontal plane slices at landmark mean-Y heights."""
    import canonical_measure as cm

    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    band_m = float(landmarks.get("band_m", 0.008))
    faces = np.asarray(faces, dtype=np.int64)
    torso_xz = _torso_center_xz(verts_scaled, joints_scaled, axis=axis)
    other = [i for i in range(3) if i != axis]
    out = {}
    for key in GIRTH_KEYS:
        spec = landmarks.get(key)
        if not spec or "vertex_ids" not in spec:
            out[key] = None
            continue
        ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts_scaled.shape[0]]
        if len(ids) < 3:
            out[key] = None
            continue
        ring = verts_scaled[ids]
        y0 = float(np.mean(ring[:, axis]))
        if key in _LIMB_GIRTH_KEYS:
            center_xz = (float(ring[:, other[0]].mean()), float(ring[:, other[1]].mean()))
            prefer_torso = False
        else:
            center_xz = torso_xz
            prefer_torso = True
        girth = cm.girth_cm_at_y_near(
            verts_scaled,
            faces,
            y0,
            center_xz,
            axis=axis,
            prefer_torso=prefer_torso,
        )
        # Reject absurd limb slices (e.g. whole-body loop) → landmark-ring fallback
        if girth is not None and key in _LIMB_GIRTH_KEYS and girth > 80.0:
            girth = None
        if girth is None:
            peri_m = girth_from_landmark_ring(
                verts_scaled, ids, axis=axis, band_m=band_m
            )
            girth = None if peri_m is None else float(peri_m * 100.0)
        out[key] = girth
    return out


def _landmark_mean_y(verts_scaled, landmarks, key, axis=1):
    """Mean axis coordinate of a landmark ring, or None if missing."""
    spec = landmarks.get(key)
    if not spec or "vertex_ids" not in spec:
        return None
    ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts_scaled.shape[0]]
    if len(ids) < 3:
        return None
    return float(np.mean(np.asarray(verts_scaled, dtype=np.float64)[ids, int(axis)]))


def _ystar_from_profile(profile, y_a, y_b, mode):
    """Pick y of min/max finite perim in [min(y_a,y_b), max(y_a,y_b)].

    ``profile`` rows: y, perim_m, ...  ``mode`` is 'min' or 'max'.
    Returns None if no finite samples in the band.
    """
    if y_a is None or y_b is None or profile is None or len(profile) == 0:
        return None
    y_lo = float(min(y_a, y_b))
    y_hi = float(max(y_a, y_b))
    ys = np.asarray(profile[:, 0], dtype=np.float64)
    peri = np.asarray(profile[:, 1], dtype=np.float64)
    mask = (ys >= y_lo) & (ys <= y_hi) & np.isfinite(peri)
    if not np.any(mask):
        return None
    sub_y = ys[mask]
    sub_p = peri[mask]
    if mode == "min":
        return float(sub_y[int(np.argmin(sub_p))])
    if mode == "max":
        return float(sub_y[int(np.argmax(sub_p))])
    raise ValueError("mode must be 'min' or 'max'")


def _detect_y_crotch(profile, rel_drop=0.25):
    """First Y toward feet where torso perim/width collapses (leg split).

    Relative drop only (no cm). Returns None if not found.
    """
    if profile is None or len(profile) < 3:
        return None
    order = np.argsort(np.asarray(profile[:, 0], dtype=np.float64))
    ys = np.asarray(profile[order, 0], dtype=np.float64)
    peri = np.asarray(profile[order, 1], dtype=np.float64)
    width = np.asarray(profile[order, 2], dtype=np.float64)
    for i in range(1, len(ys)):
        p0, p1 = peri[i - 1], peri[i]
        if np.isfinite(p0) and np.isfinite(p1) and p0 > 0.4:
            if p1 < (1.0 - float(rel_drop)) * p0:
                return float(ys[i])
        w0, w1 = width[i - 1], width[i]
        if np.isfinite(w0) and np.isfinite(w1) and w0 > 0.12:
            if w1 < 0.6 * w0:
                return float(ys[i])
    return None


def _detect_y_crotch_loops(
    verts_scaled, faces, center_xz, y_knee, y_hip, axis=1, n=50
):
    """Canonical crotch: scan knee→hip; first height with a single torso loop.

    Identity pose often keeps two leg loops until they merge at the crotch.
    """
    import canonical_measure as cm

    if y_knee is None or y_hip is None:
        return None
    ys = np.linspace(float(y_knee), float(y_hip), int(n))
    saw_split = False
    for y in ys:
        loops = cm.slice_loops(verts_scaled, faces, float(y), axis=axis)
        n_loops = len(loops) if loops else 0
        if n_loops >= 2:
            saw_split = True
            continue
        if saw_split and n_loops == 1:
            lp = cm.torso_loop(loops, center_xz, axis=axis)
            if lp is not None and lp.shape[0] >= 3:
                return float(y)
    return None


def _ramanujan_girth_cm(half_width_cm, half_depth_cm):
    """Ramanujan ellipse perimeter (cm) from semi-axes."""
    a = abs(float(half_width_cm))
    b = abs(float(half_depth_cm))
    if a <= 0.0 or b <= 0.0:
        return None
    return float(
        np.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))
    )


def _mask_body_row_span(mask):
    """Inclusive (row0, row1) of nonzero mask rows, or None."""
    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0:
        return None
    rows = np.where(m.any(axis=1))[0]
    if rows.size < 2:
        return None
    return int(rows[0]), int(rows[-1])


def _mask_extent_px_at_row(mask, row):
    """Horizontal extent in pixels of mask at ``row``, or None."""
    m = np.asarray(mask)
    r = int(row)
    if m.ndim != 2 or r < 0 or r >= m.shape[0]:
        return None
    cols = np.where(m[r] > 0)[0]
    if cols.size < 2:
        return None
    return float(cols[-1] - cols[0] + 1)


def _mesh_y_to_mask_row(y, verts_scaled, mask, axis=1):
    """Map scaled mesh Y to a person-mask row (head→feet).

    SMPL canonical meshes have head at +Y and feet at -Y. Image masks have
    head near the top row (r0) and feet near the bottom row (r1).
    """
    span = _mask_body_row_span(mask)
    if span is None:
        return None
    r0, r1 = span
    ys = np.asarray(verts_scaled, dtype=np.float64)[:, int(axis)]
    y_head = float(np.max(ys))
    y_feet = float(np.min(ys))
    denom = y_feet - y_head
    if abs(denom) < 1e-9:
        return None
    t = (float(y) - y_head) / denom
    t = float(np.clip(t, 0.0, 1.0))
    return int(round(r0 + t * (r1 - r0)))


def _mask_row_to_mesh_y(row, verts_scaled, mask, axis=1):
    """Inverse of ``_mesh_y_to_mask_row``: person-mask row → scaled mesh Y."""
    span = _mask_body_row_span(mask)
    if span is None:
        return None
    r0, r1 = span
    denom_r = float(r1 - r0)
    if abs(denom_r) < 1e-9:
        return None
    ys = np.asarray(verts_scaled, dtype=np.float64)[:, int(axis)]
    y_head = float(np.max(ys))
    y_feet = float(np.min(ys))
    t = (float(row) - float(r0)) / denom_r
    t = float(np.clip(t, 0.0, 1.0))
    return float(y_head + t * (y_feet - y_head))

def _side_mask_waist_y(verts_scaled, side_mask, y_lo, y_hi, axis=1):
    """Mesh Y of a local minimum of side-mask horizontal extent in [y_lo, y_hi].
    Uses an interior local min (not band endpoints). Endpoint global-mins are
    rejected because side silhouettes often taper toward the armpit/shoulder
    and would otherwise always pick ``y_hi``. Returns None if no valid valley.
    """
    if side_mask is None or y_lo is None or y_hi is None:
        return None
    r_a = _mesh_y_to_mask_row(y_lo, verts_scaled, side_mask, axis=axis)
    r_b = _mesh_y_to_mask_row(y_hi, verts_scaled, side_mask, axis=axis)
    if r_a is None or r_b is None:
        return None
    r_lo = min(int(r_a), int(r_b))
    r_hi = max(int(r_a), int(r_b))
    if r_hi - r_lo < 4:
        return None
    exts = {}
    for r in range(r_lo, r_hi + 1):
        ext = _mask_extent_px_at_row(side_mask, r)
        if ext is not None:
            exts[r] = float(ext)
    if len(exts) < 5:
        return None
    candidates = []
    for r in range(r_lo + 1, r_hi):
        if r not in exts:
            continue
        # Nearest valid neighbors for a discrete local min.
        left = r - 1
        while left >= r_lo and left not in exts:
            left -= 1
        right = r + 1
        while right <= r_hi and right not in exts:
            right += 1
        if left < r_lo or right > r_hi:
            continue
        if left not in exts or right not in exts:
            continue
        e = exts[r]
        if e < exts[left] and e <= exts[right]:
            candidates.append((e, r))
    if not candidates:
        return None
    # Strongest (narrowest) interior valley.
    candidates.sort(key=lambda t: t[0])
    best_row = int(candidates[0][1])
    return _mask_row_to_mesh_y(best_row, verts_scaled, side_mask, axis=axis)


def _side_depth_cm_at_y(y, verts_scaled, side_mask, height_cm, axis=1):
    """Side-silhouette depth (cm) at mesh height ``y`` via height-scaled mask."""
    if side_mask is None or height_cm is None or float(height_cm) <= 0:
        return None
    span = _mask_body_row_span(side_mask)
    if span is None:
        return None
    r0, r1 = span
    body_px = float(r1 - r0 + 1)
    if body_px < 8.0:
        return None
    row = _mesh_y_to_mask_row(y, verts_scaled, side_mask, axis=axis)
    if row is None:
        return None
    # Local max depth in a small vertical band (relative to body height).
    band = max(1, int(round(0.01 * body_px)))
    lo = max(r0, row - band)
    hi = min(r1, row + band)
    best = None
    for r in range(lo, hi + 1):
        d = _mask_extent_px_at_row(side_mask, r)
        if d is None:
            continue
        if best is None or d > best:
            best = d
    if best is None:
        return None
    px_per_cm = body_px / float(height_cm)
    return float(best / px_per_cm)


def _slice_width_cm_at_y(verts_scaled, faces, y, center_xz, axis=1):
    """Horizontal torso-loop width (cm) at ``y``."""
    import canonical_measure as cm

    loops = cm.slice_loops(verts_scaled, faces, float(y), axis=axis)
    lp = cm.torso_loop(loops, center_xz, axis=axis)
    if lp is None or lp.shape[0] < 3:
        return None
    other = [i for i in range(3) if i != int(axis)]
    # Width = extent on X (first non-axis horizontal when axis=Y).
    return float(np.ptp(lp[:, other[0]]) * 100.0)

def _slice_depth_cm_at_y(verts_scaled, faces, y, center_xz, axis=1):
    """Horizontal torso-loop depth (cm) at ``y`` (extent on Z when axis=Y)."""
    import canonical_measure as cm
    loops = cm.slice_loops(verts_scaled, faces, float(y), axis=axis)
    lp = cm.torso_loop(loops, center_xz, axis=axis)
    if lp is None or lp.shape[0] < 3:
        return None
    other = [i for i in range(3) if i != int(axis)]
    # Depth = extent on Z (second non-axis horizontal when axis=Y).
    return float(np.ptp(lp[:, other[1]]) * 100.0)

def compute_posed_profile_ystar(
    verts_scaled, faces, landmarks=None, joints_scaled=None, n_profile=200
):
    """Mesh-derived waist/hips Y* (no cm hardcodes).

    Hips Y* = midpoint(belly landmark Y, hips landmark Y).
    Waist Y* = midpoint(argmin girth in [chest, hips*], hips*).
    Also detects crotch Y from profile bifurcation for meta/debug.
    """
    import canonical_measure as cm

    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    faces = np.asarray(faces, dtype=np.int64)
    torso_xz = _torso_center_xz(verts_scaled, joints_scaled, axis=axis)

    y_land = {}
    for key in ("chest", "belly", "hips", "thigh", "waist", "neck", "wrist", "ankle"):
        y_land[key] = _landmark_mean_y(verts_scaled, landmarks, key, axis=axis)

    # Profile span: landmarks + room toward feet for crotch detection.
    span_ys = [
        y_land.get("thigh"),
        y_land.get("belly"),
        y_land.get("hips"),
        y_land.get("chest"),
    ]
    span_ys = [y for y in span_ys if y is not None]
    profile = None
    if len(span_ys) >= 2:
        y_lo = min(span_ys)
        y_hi = max(span_ys)
        # Extend slightly toward feet past thigh for crotch collapse.
        if y_land.get("thigh") is not None:
            span = abs(y_hi - y_lo)
            y_lo = min(y_lo, float(y_land["thigh"]) - 0.05 * max(span, 0.2))
            y_hi = max(y_hi, float(y_land["thigh"]) + 0.15 * max(span, 0.2))
        profile = cm.torso_profile(
            verts_scaled,
            faces,
            y_lo,
            y_hi,
            torso_xz,
            n=int(n_profile),
            axis=axis,
        )

    y_crotch = _detect_y_crotch(profile)
    y_star = dict(y_land)

    # Hips: midpoint of belly and hips landmark rings (trochanter/upper-hip band).
    y_belly = y_land.get("belly")
    y_hips_land = y_land.get("hips")
    y_hips_star = None
    if y_belly is not None and y_hips_land is not None:
        y_hips_star = 0.5 * (float(y_belly) + float(y_hips_land))
    elif y_hips_land is not None:
        y_hips_star = float(y_hips_land)
    if y_hips_star is not None:
        y_star["hips"] = float(y_hips_star)

    # Waist: midpoint of profile min (chest→hips*) and hips*.
    y_chest = y_land.get("chest")
    y_w0 = None
    if y_hips_star is not None:
        y_w0 = _ystar_from_profile(profile, y_chest, y_hips_star, mode="min")
    else:
        y_w0 = _ystar_from_profile(
            profile, y_land.get("hips"), y_chest, mode="min"
        )
    if y_w0 is not None and y_hips_star is not None:
        y_star["waist"] = 0.5 * (float(y_w0) + float(y_hips_star))
    elif y_w0 is not None:
        y_star["waist"] = float(y_w0)

    return {
        "y_landmark": y_land,
        "y_star": y_star,
        "y_waist_min": float(y_w0) if y_w0 is not None else None,
        "y_crotch": float(y_crotch) if y_crotch is not None else None,
        "profile": profile,
        "torso_xz": torso_xz,
        "axis": axis,
    }


# Relative gate: plane/nearest loop vs landmark-ring perimeter.
_LIMB_RING_RATIO_MAX = 1.5
_SIDE_FUSION_KEYS = ("waist", "hips", "chest", "belly")


def measure_girths_posed_profile_cm(
    verts_scaled,
    faces,
    landmarks=None,
    joints_scaled=None,
    n_profile=200,
    side_mask=None,
    height_cm=None,
):
    """Plane-slice girths; waist/hips Y* from landmark midpoints + profile min.

    When ``side_mask`` is provided, torso keys in ``_SIDE_FUSION_KEYS`` use
    mesh slice width × side-mask depth ellipse (Ramanujan) instead of hull
    perimeter. Limb/neck loops rejected if ≫ landmark-ring girth.
    Returns (girths_dict, meta_dict).
    """
    import canonical_measure as cm

    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    band_m = float(landmarks.get("band_m", 0.008))
    faces = np.asarray(faces, dtype=np.int64)
    other = [i for i in range(3) if i != axis]

    meta = compute_posed_profile_ystar(
        verts_scaled,
        faces,
        landmarks=landmarks,
        joints_scaled=joints_scaled,
        n_profile=n_profile,
    )
    y_star = meta["y_star"]
    torso_xz = meta["torso_xz"]
    side_used = side_mask is not None and height_cm is not None
    side_meta = {}
    out = {}
    for key in GIRTH_KEYS:
        spec = landmarks.get(key)
        if not spec or "vertex_ids" not in spec:
            out[key] = None
            continue
        ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts_scaled.shape[0]]
        if len(ids) < 3:
            out[key] = None
            continue
        ring = verts_scaled[ids]
        y0 = y_star.get(key)
        if y0 is None:
            y0 = float(np.mean(ring[:, axis]))
        ring_peri_m = girth_from_landmark_ring(
            verts_scaled, ids, axis=axis, band_m=band_m
        )
        ring_cm = None if ring_peri_m is None else float(ring_peri_m * 100.0)
        girth = None
        source = "plane"
        if side_used and key in _SIDE_FUSION_KEYS:
            w_cm = _slice_width_cm_at_y(
                verts_scaled, faces, float(y0), torso_xz, axis=axis
            )
            d_cm = _side_depth_cm_at_y(
                float(y0), verts_scaled, side_mask, height_cm, axis=axis
            )
            if w_cm is not None and d_cm is not None and w_cm > 0 and d_cm > 0:
                girth = _ramanujan_girth_cm(0.5 * w_cm, 0.5 * d_cm)
                source = "ellipse_side"
                side_meta[key] = {
                    "width_cm": float(w_cm),
                    "depth_cm": float(d_cm),
                    "y": float(y0),
                }

        if girth is None:
            if key in _LIMB_GIRTH_KEYS:
                center_xz = (
                    float(ring[:, other[0]].mean()),
                    float(ring[:, other[1]].mean()),
                )
                prefer_torso = False
            else:
                center_xz = torso_xz
                prefer_torso = True
            girth = cm.girth_cm_at_y_near(
                verts_scaled,
                faces,
                float(y0),
                center_xz,
                axis=axis,
                prefer_torso=prefer_torso,
            )
            source = "plane"

        # Reject absurd limb/neck slices (torso contamination) → ring fallback.
        if girth is not None and key in _LIMB_GIRTH_KEYS and girth > 80.0:
            girth = None
        if (
            girth is not None
            and ring_cm is not None
            and ring_cm > 0
            and key in (_LIMB_GIRTH_KEYS + ("neck",))
            and girth > _LIMB_RING_RATIO_MAX * ring_cm
        ):
            girth = None
        if girth is None:
            girth = ring_cm
            source = "landmark_ring"
        out[key] = girth
        if key in _SIDE_FUSION_KEYS or key in (_LIMB_GIRTH_KEYS + ("neck",)):
            side_meta.setdefault(key, {})
            if isinstance(side_meta.get(key), dict):
                side_meta[key]["source"] = source
            else:
                side_meta[key] = {"source": source}

    meta["side_fusion"] = bool(side_used)
    meta["girth_meta"] = side_meta
    return out, meta


# DISABLED: not part of HMR2 canonical_multiview product path (measure_all_canonical Path A)
if False:
    def measure_all_canonical(
        vertices,
        faces,
        height_cm,
        joints3d=None,
        landmarks_path=None,
        calibration_path=None,
    ):
        """Path A: measure height-scaled canonical (identity-pose) mesh with plane slices."""
        landmarks = load_landmarks(landmarks_path)
        axis = _axis_index(landmarks.get("axis", 1))
        faces = np.asarray(faces, dtype=np.int64)
        verts_s, joints_s, scale = scale_to_height(
            vertices, height_cm, axis=axis, joints3d=joints3d
        )
        raw = {}
        raw.update(
            measure_lengths_cm(
                joints_s, height_cm, vertices_scaled=verts_s, landmarks=landmarks
            )
        )
        raw.update(
            measure_girths_canonical_cm(
                verts_s, faces, landmarks=landmarks, joints_scaled=joints_s
            )
        )
        ordered_raw = {k: raw.get(k) for k in ALL_KEYS}
        calibrated, cal_meta = apply_calibration(
            ordered_raw, calibration_path=calibration_path
        )
        return {
            "method": "mesh_slice_hmr2_canonical",
            "height_cm": float(height_cm),
            "scale": scale,
            "raw_cm": ordered_raw,
            "measurements_cm": calibrated,
            "calibration": cal_meta,
            "vertices_scaled": verts_s,
            "joints_scaled": joints_s,
            "faces": faces,
        }


# END DISABLED

# DISABLED: not part of HMR2 canonical_multiview product path (measure_all_posed_plane_slice)
if False:
    def measure_all_posed_plane_slice(
        vertices,
        faces,
        height_cm,
        joints3d=None,
        landmarks_path=None,
        calibration_path=None,
        side_mask=None,
    ):
        """Posed mesh + plane-slice girths; waist/hips Y* midpoint rules.

        Optional ``side_mask`` enables ellipse fusion (mesh width × side depth)
        for waist/hips/chest/belly.
        """
        landmarks = load_landmarks(landmarks_path)
        axis = _axis_index(landmarks.get("axis", 1))
        faces = np.asarray(faces, dtype=np.int64)
        verts_s, joints_s, scale = scale_to_height(
            vertices, height_cm, axis=axis, joints3d=joints3d
        )
        raw = {}
        raw.update(
            measure_lengths_cm(
                joints_s, height_cm, vertices_scaled=verts_s, landmarks=landmarks
            )
        )
        girths, profile_meta = measure_girths_posed_profile_cm(
            verts_s,
            faces,
            landmarks=landmarks,
            joints_scaled=joints_s,
            side_mask=side_mask,
            height_cm=height_cm,
        )
        raw.update(girths)
        ordered_raw = {k: raw.get(k) for k in ALL_KEYS}
        calibrated, cal_meta = apply_calibration(
            ordered_raw, calibration_path=calibration_path
        )
        y_star = profile_meta.get("y_star") or {}
        y_land = profile_meta.get("y_landmark") or {}
        out = {
            "method": "mesh_slice_hmr2_posed_plane",
            "height_cm": float(height_cm),
            "scale": scale,
            "raw_cm": ordered_raw,
            "measurements_cm": calibrated,
            "calibration": cal_meta,
            "vertices_scaled": verts_s,
            "joints_scaled": joints_s,
            "faces": faces,
            "y_star": {k: float(v) for k, v in y_star.items() if v is not None},
            "y_landmark": {k: float(v) for k, v in y_land.items() if v is not None},
            "posed_profile": profile_meta.get("profile"),
            "side_fusion": bool(profile_meta.get("side_fusion")),
            "girth_meta": profile_meta.get("girth_meta") or {},
        }
        if profile_meta.get("y_crotch") is not None:
            out["y_crotch"] = float(profile_meta["y_crotch"])
        if profile_meta.get("y_waist_min") is not None:
            out["y_waist_min"] = float(profile_meta["y_waist_min"])
        return out


# END DISABLED

def _detect_y_armpit(verts_scaled, faces, center_xz, y_hi, y_lo, axis=1, n=40):
    """Scan down from shoulder: first height with a single torso-containing loop.

    On identity pose, upper slices often merge arms+torso (multiple loops or
    a very wide single loop). Armpit is the highest Y (scanning down) where
    exactly one loop contains the body axis after having seen multi-loop cuts.
    Falls back to a relative width drop vs the top sample when loop count never
    exceeds 1.
    """
    import canonical_measure as cm

    if y_hi is None or y_lo is None:
        return None
    y_top = float(max(y_hi, y_lo))
    y_bot = float(min(y_hi, y_lo))
    if abs(y_top - y_bot) < 1e-6:
        return None
    # Scan downward (toward feet: increasing Y if y-up head-negative... SMPL
    # often has head at +Y; our posed path treats feet as larger Y via crotch
    # scan ascending. Use linspace from y_hi toward y_lo as given by caller.)
    ys = np.linspace(float(y_hi), float(y_lo), int(n))
    widths = []
    n_loops = []
    for y in ys:
        loops = cm.slice_loops(verts_scaled, faces, float(y), axis=axis)
        n_loops.append(len(loops) if loops else 0)
        lp = cm.torso_loop(loops, center_xz, axis=axis) if loops else None
        if lp is None or lp.shape[0] < 3:
            widths.append(np.nan)
        else:
            other = [i for i in range(3) if i != int(axis)]
            widths.append(float(np.ptp(lp[:, other[0]])))
    saw_multi = False
    for i, (y, nl) in enumerate(zip(ys, n_loops)):
        if nl >= 2:
            saw_multi = True
            continue
        if saw_multi and nl == 1:
            return float(y)
    # Width-drop fallback: first sample where width < 0.85 * top finite width.
    w0 = None
    for w in widths:
        if np.isfinite(w) and w > 0:
            w0 = float(w)
            break
    if w0 is None:
        return None
    for y, w in zip(ys, widths):
        if np.isfinite(w) and w < 0.85 * w0:
            return float(y)
    return float(ys[len(ys) // 3])


def _ystar_from_profile_zmax(profile, y_a, y_b):
    """Y of max anterior Z (profile col zmax) in [min(ya,yb), max(ya,yb)]."""
    if y_a is None or y_b is None or profile is None or len(profile) == 0:
        return None
    if profile.shape[1] < 5:
        return None
    y_lo = float(min(y_a, y_b))
    y_hi = float(max(y_a, y_b))
    ys = np.asarray(profile[:, 0], dtype=np.float64)
    zmax = np.asarray(profile[:, 4], dtype=np.float64)
    mask = (ys >= y_lo) & (ys <= y_hi) & np.isfinite(zmax)
    if not np.any(mask):
        return None
    sub_y = ys[mask]
    sub_z = zmax[mask]
    return float(sub_y[int(np.argmax(sub_z))])


def compute_canonical_ystar(
    verts_scaled,
    faces,
    landmarks=None,
    joints_scaled=None,
    n_profile=200,
    side_mask=None,
):
    """Topological + profile Y* for identity-pose canonical_multiview mesh.

    Product waist* is at-navel ``belly*`` (anterior Z-max). Mesh girth argmin
    ``y_w0`` is natural-min meta (``y_waist_min``) and bounds hips* search only —
    it does not set product waist*. Side-mask valley is ``y_waist_photo`` for
    debug only. Hips* = girth argmax in [crotch, y_w0]. Chest* unchanged.
    Falls back to landmark Y on order fail.
    """
    import canonical_measure as cm

    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    faces = np.asarray(faces, dtype=np.int64)
    torso_xz = _torso_center_xz(verts_scaled, joints_scaled, axis=axis)

    y_land = {}
    for key in ("chest", "belly", "hips", "thigh", "waist", "neck", "wrist", "ankle"):
        y_land[key] = _landmark_mean_y(verts_scaled, landmarks, key, axis=axis)

    # Shoulder Y from joints when available (armpit scan upper bound).
    y_shoulder = None
    if joints_scaled is not None:
        j = np.asarray(joints_scaled, dtype=np.float64)
        if j.shape[0] > max(_J_L_SHOULDER, _J_R_SHOULDER):
            y_shoulder = 0.5 * (
                float(j[_J_L_SHOULDER, axis]) + float(j[_J_R_SHOULDER, axis])
            )
    if y_shoulder is None:
        y_shoulder = y_land.get("chest")
        if y_land.get("neck") is not None and y_shoulder is not None:
            y_shoulder = 0.5 * (float(y_land["neck"]) + float(y_shoulder))
        elif y_land.get("neck") is not None:
            y_shoulder = float(y_land["neck"])

    span_ys = [
        y_land.get("thigh"),
        y_land.get("belly"),
        y_land.get("hips"),
        y_land.get("chest"),
        y_shoulder,
    ]
    span_ys = [y for y in span_ys if y is not None]
    profile = None
    if len(span_ys) >= 2:
        y_lo = min(span_ys)
        y_hi = max(span_ys)
        if y_land.get("thigh") is not None:
            span = abs(y_hi - y_lo)
            y_lo = min(y_lo, float(y_land["thigh"]) - 0.05 * max(span, 0.2))
            y_hi = max(y_hi, float(y_land["thigh"]) + 0.15 * max(span, 0.2))
        if y_shoulder is not None:
            y_hi = max(y_hi, float(y_shoulder))
        profile = cm.torso_profile(
            verts_scaled,
            faces,
            y_lo,
            y_hi,
            torso_xz,
            n=int(n_profile),
            axis=axis,
        )

    y_crotch = _detect_y_crotch(profile)
    if y_crotch is None:
        y_crotch = _detect_y_crotch_loops(
            verts_scaled,
            faces,
            torso_xz,
            y_knee=y_land.get("thigh"),
            y_hip=y_land.get("hips") if y_land.get("hips") is not None else y_land.get("belly"),
            axis=axis,
        )
    # Armpit: scan from shoulder toward chest/belly.
    y_armpit_lo = y_land.get("chest")
    if y_armpit_lo is None:
        y_armpit_lo = y_land.get("belly")
    y_armpit = _detect_y_armpit(
        verts_scaled,
        faces,
        torso_xz,
        y_hi=y_shoulder,
        y_lo=y_armpit_lo,
        axis=axis,
    )

    y_star = dict(y_land)
    order_ok = True
    fallback_keys = []
    waist_source = None
    y_waist_photo = None

    y_belly_land = y_land.get("belly")
    y_hips_land = y_land.get("hips")

    # L = armpit - crotch for fractional belly / waist bands.
    L = None
    if y_armpit is not None and y_crotch is not None:
        L = abs(float(y_armpit) - float(y_crotch))

    # Mesh girth argmin (natural waist* + bounds hips*).
    y_w0 = None
    y_waist_lo = y_hips_land if y_hips_land is not None else y_belly_land
    y_waist_hi = y_armpit
    if L is not None and L > 1e-6 and y_crotch is not None and y_armpit is not None:
        sign = 1.0 if float(y_armpit) >= float(y_crotch) else -1.0
        y_upper = float(y_crotch) + sign * 0.80 * L
        if sign > 0:
            y_waist_hi = min(float(y_armpit), y_upper)
        else:
            y_waist_hi = max(float(y_armpit), y_upper)
    if y_waist_lo is not None:
        y_w0 = _ystar_from_profile(profile, y_waist_lo, y_waist_hi, mode="min")

    # Hips*: seat = girth argmax in [crotch, y_w0] — frozen to mesh min bound.
    y_hips_star = None
    if y_crotch is not None and y_w0 is not None:
        y_hips_star = _ystar_from_profile(profile, y_crotch, y_w0, mode="max")
    if y_hips_star is None and y_hips_land is not None:
        y_hips_star = float(y_hips_land)
    if y_hips_star is not None:
        y_star["hips"] = float(y_hips_star)

    # Belly: anterior Z-max in [crotch+0.25L, crotch+0.65L].
    y_belly_star = y_belly_land
    if L is not None and L > 1e-6 and y_crotch is not None:
        sign = 1.0 if float(y_armpit) >= float(y_crotch) else -1.0
        y_b0 = float(y_crotch) + sign * 0.25 * L
        y_b1 = float(y_crotch) + sign * 0.65 * L
        y_bz = _ystar_from_profile_zmax(profile, y_b0, y_b1)
        if y_bz is not None:
            y_belly_star = y_bz
    if y_belly_star is not None:
        y_star["belly"] = float(y_belly_star)

    # Chest: anterior Z-max in [mid(belly*, armpit), armpit] — never waist*.
    y_chest_lo = None
    yb = y_star.get("belly")
    if yb is not None and y_armpit is not None:
        y_chest_lo = 0.5 * (float(yb) + float(y_armpit))
    elif y_land.get("chest") is not None:
        y_chest_lo = float(y_land["chest"])
    y_chest_star = _ystar_from_profile_zmax(profile, y_chest_lo, y_armpit)
    if y_chest_star is not None:
        y_star["chest"] = float(y_chest_star)

    # Product waist* = at-navel belly* (may equal belly). y_w0 remains natural
    # min for hips* bound + y_waist_min meta only. Side-mask valley is debug.
    if y_star.get("belly") is not None:
        y_star["waist"] = float(y_star["belly"])
        waist_source = "belly_star"
    elif y_w0 is not None:
        y_star["waist"] = float(y_w0)
        waist_source = "mesh_girth_min"
    y_photo_lo = y_hips_land if y_hips_land is not None else y_w0
    y_photo_hi = y_armpit if y_armpit is not None else y_waist_hi
    if side_mask is not None and y_photo_lo is not None and y_photo_hi is not None:
        y_waist_photo = _side_mask_waist_y(
            verts_scaled,
            side_mask,
            y_photo_lo,
            y_photo_hi,
            axis=axis,
        )

    def _toward_head(y):
        if y is None or y_crotch is None:
            return None
        if y_armpit is not None:
            return (float(y) - float(y_crotch)) * (
                1.0 if float(y_armpit) >= float(y_crotch) else -1.0
            )
        return float(y_crotch) - float(y)

    # Anatomical order + min separation vs L. Waist may equal belly (at-navel).
    t_chest = _toward_head(y_star.get("chest"))
    t_waist = _toward_head(y_star.get("waist"))
    t_belly = _toward_head(y_star.get("belly"))
    t_hips = _toward_head(y_star.get("hips"))
    t_mid = None
    if t_waist is not None and t_belly is not None:
        t_mid = max(t_waist, t_belly)
    elif t_waist is not None:
        t_mid = t_waist
    elif t_belly is not None:
        t_mid = t_belly

    min_sep = 0.05 * float(L) if L is not None and L > 1e-6 else None

    if (
        t_chest is not None
        and t_mid is not None
        and t_hips is not None
        and y_crotch is not None
    ):
        if not (t_chest > t_mid > t_hips > 0):
            order_ok = False
        elif min_sep is not None:
            # Chest vs mid-torso (belly/waist); no waist-vs-belly sep (may coincide).
            if (t_chest - t_mid) < min_sep:
                order_ok = False
            if t_belly is not None and (t_chest - t_belly) < min_sep:
                order_ok = False
    elif y_crotch is None or y_armpit is None:
        order_ok = False

    if not order_ok:
        for key in ("chest", "waist", "belly", "hips"):
            if y_land.get(key) is not None:
                y_star[key] = float(y_land[key])
                fallback_keys.append(key)
        if "waist" in fallback_keys:
            waist_source = "landmark_fallback"

    return {
        "y_landmark": y_land,
        "y_star": y_star,
        "y_waist_min": float(y_w0) if y_w0 is not None else None,
        "y_waist_photo": float(y_waist_photo) if y_waist_photo is not None else None,
        "waist_source": waist_source,
        "y_crotch": float(y_crotch) if y_crotch is not None else None,
        "y_armpit": float(y_armpit) if y_armpit is not None else None,
        "y_shoulder": float(y_shoulder) if y_shoulder is not None else None,
        "L": float(L) if L is not None else None,
        "order_ok": bool(order_ok),
        "fallback_keys": list(fallback_keys),
        "profile": profile,
        "torso_xz": torso_xz,
        "axis": axis,
    }


def measure_girths_canonical_multiview_cm(
    verts_scaled,
    faces,
    landmarks=None,
    joints_scaled=None,
    n_profile=200,
    side_mask=None,
    height_cm=None,
):
    """Plane-slice girths at canonical_multiview Y*.

    When ``side_mask`` is provided, torso keys in ``_SIDE_FUSION_KEYS`` use
    mesh slice width × side-mask depth ellipse (Ramanujan), same as posed path.
    """
    import canonical_measure as cm

    landmarks = landmarks or load_landmarks()
    axis = _axis_index(landmarks.get("axis", 1))
    band_m = float(landmarks.get("band_m", 0.008))
    faces = np.asarray(faces, dtype=np.int64)
    other = [i for i in range(3) if i != axis]

    meta = compute_canonical_ystar(
        verts_scaled,
        faces,
        landmarks=landmarks,
        joints_scaled=joints_scaled,
        n_profile=n_profile,
        side_mask=side_mask,
    )
    y_star = meta["y_star"]
    torso_xz = meta["torso_xz"]
    side_used = side_mask is not None and height_cm is not None
    girth_meta = {}

    out = {}
    for key in GIRTH_KEYS:
        spec = landmarks.get(key)
        if not spec or "vertex_ids" not in spec:
            out[key] = None
            continue
        ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts_scaled.shape[0]]
        if len(ids) < 3:
            out[key] = None
            continue
        ring = verts_scaled[ids]
        y0 = y_star.get(key)
        if y0 is None:
            y0 = float(np.mean(ring[:, axis]))
        ring_peri_m = girth_from_landmark_ring(
            verts_scaled, ids, axis=axis, band_m=band_m
        )
        ring_cm = None if ring_peri_m is None else float(ring_peri_m * 100.0)

        girth = None
        source = "plane"
        w_cm = None
        d_cm = None
        d_mesh_cm = None
        d_mask_cm = None
        plane_cm = None
        if side_used and key in _SIDE_FUSION_KEYS:
            w_cm = _slice_width_cm_at_y(
                verts_scaled, faces, float(y0), torso_xz, axis=axis
            )
            d_mesh_cm = _slice_depth_cm_at_y(
                verts_scaled, faces, float(y0), torso_xz, axis=axis
            )
            d_mask_cm = _side_depth_cm_at_y(
                float(y0), verts_scaled, side_mask, height_cm, axis=axis
            )
            # Photo may thin an oversized mesh; never inflate past mesh depth
            # (loose clothes / mask noise can make mask depth larger).
            if d_mesh_cm is not None and d_mask_cm is not None:
                d_cm = float(min(d_mesh_cm, d_mask_cm))
            elif d_mask_cm is not None:
                d_cm = float(d_mask_cm)
            elif d_mesh_cm is not None:
                d_cm = float(d_mesh_cm)
            if w_cm is not None and d_cm is not None and w_cm > 0 and d_cm > 0:
                girth = _ramanujan_girth_cm(0.5 * w_cm, 0.5 * d_cm)
                source = "ellipse_side"

        if girth is None:
            if key in _LIMB_GIRTH_KEYS:
                center_xz = (
                    float(ring[:, other[0]].mean()),
                    float(ring[:, other[1]].mean()),
                )
                prefer_torso = False
            else:
                center_xz = torso_xz
                prefer_torso = True
            girth = cm.girth_cm_at_y_near(
                verts_scaled,
                faces,
                float(y0),
                center_xz,
                axis=axis,
                prefer_torso=prefer_torso,
            )
            source = "plane"
            plane_cm = girth
        elif key in _SIDE_FUSION_KEYS:
            # Ablation: also record plane hull at same Y* for audit.
            plane_cm = cm.girth_cm_at_y_near(
                verts_scaled,
                faces,
                float(y0),
                torso_xz,
                axis=axis,
                prefer_torso=True,
            )

        if girth is not None and key in _LIMB_GIRTH_KEYS and girth > 80.0:
            girth = None
        if (
            girth is not None
            and ring_cm is not None
            and ring_cm > 0
            and key in (_LIMB_GIRTH_KEYS + ("neck",))
            and girth > _LIMB_RING_RATIO_MAX * ring_cm
        ):
            girth = None
        if girth is None:
            girth = ring_cm
            source = "landmark_ring"
        out[key] = girth
        entry = {"source": source, "y": float(y0)}
        if w_cm is not None:
            entry["width_cm"] = float(w_cm)
        if d_cm is not None:
            entry["depth_cm"] = float(d_cm)
        if d_mesh_cm is not None:
            entry["mesh_depth_cm"] = float(d_mesh_cm)
        if d_mask_cm is not None:
            entry["mask_depth_cm"] = float(d_mask_cm)
        if plane_cm is not None:
            entry["plane_hull_cm"] = float(plane_cm)
        if source != "ellipse_side" and key in _SIDE_FUSION_KEYS and side_used:
            entry["fusion_fallback"] = True
        girth_meta[key] = entry

    # Apparel / trouser-band waist at landmark waist Y (Path C extra; not in GIRTH_KEYS).
    y_apparel = (meta.get("y_landmark") or {}).get("waist")
    if y_apparel is not None:
        y_ap = float(y_apparel)
        w_cm = None
        d_cm = None
        d_mesh_cm = None
        d_mask_cm = None
        plane_cm = None
        girth = None
        source = "plane"
        if side_used:
            w_cm = _slice_width_cm_at_y(
                verts_scaled, faces, y_ap, torso_xz, axis=axis
            )
            d_mesh_cm = _slice_depth_cm_at_y(
                verts_scaled, faces, y_ap, torso_xz, axis=axis
            )
            d_mask_cm = _side_depth_cm_at_y(
                y_ap, verts_scaled, side_mask, height_cm, axis=axis
            )
            if d_mesh_cm is not None and d_mask_cm is not None:
                d_cm = float(min(d_mesh_cm, d_mask_cm))
            elif d_mask_cm is not None:
                d_cm = float(d_mask_cm)
            elif d_mesh_cm is not None:
                d_cm = float(d_mesh_cm)
            if w_cm is not None and d_cm is not None and w_cm > 0 and d_cm > 0:
                girth = _ramanujan_girth_cm(0.5 * w_cm, 0.5 * d_cm)
                source = "ellipse_side"
                plane_cm = cm.girth_cm_at_y_near(
                    verts_scaled,
                    faces,
                    y_ap,
                    torso_xz,
                    axis=axis,
                    prefer_torso=True,
                )
        if girth is None:
            girth = cm.girth_cm_at_y_near(
                verts_scaled,
                faces,
                y_ap,
                torso_xz,
                axis=axis,
                prefer_torso=True,
            )
            source = "plane"
            plane_cm = girth
        out["waist_apparel"] = girth
        entry = {"source": source, "y": y_ap}
        if w_cm is not None:
            entry["width_cm"] = float(w_cm)
        if d_cm is not None:
            entry["depth_cm"] = float(d_cm)
        if d_mesh_cm is not None:
            entry["mesh_depth_cm"] = float(d_mesh_cm)
        if d_mask_cm is not None:
            entry["mask_depth_cm"] = float(d_mask_cm)
        if plane_cm is not None:
            entry["plane_hull_cm"] = float(plane_cm)
        if source != "ellipse_side" and side_used:
            entry["fusion_fallback"] = True
        girth_meta["waist_apparel"] = entry
        meta["y_waist_apparel"] = y_ap

    meta["girth_meta"] = girth_meta
    meta["side_fusion"] = bool(side_used)
    return out, meta


def measure_all_canonical_multiview(
    vertices,
    faces,
    height_cm,
    joints3d=None,
    landmarks_path=None,
    calibration_path=None,
    shoulder_vertices=None,
    shoulder_joints3d=None,
    side_mask=None,
):
    """Path C: height-scaled identity mesh + anatomical Y* + optional side fusion.
    Optional ``shoulder_vertices``: separate posed mesh (e.g. β* + θ_front) used
    only for tip-landmark shoulder width after its own height scale.
    Optional ``side_mask``: torso girths use mesh width × side-mask depth ellipse.
    """
    landmarks = load_landmarks(landmarks_path)
    axis = _axis_index(landmarks.get("axis", 1))
    faces = np.asarray(faces, dtype=np.int64)
    verts_s, joints_s, scale = scale_to_height(
        vertices, height_cm, axis=axis, joints3d=joints3d
    )
    raw = {}
    raw.update(
        measure_lengths_cm(
            joints_s, height_cm, vertices_scaled=verts_s, landmarks=landmarks
        )
    )
    shoulder_source = "identity_tips"
    if shoulder_vertices is not None:
        sh_verts_s, _, _ = scale_to_height(
            shoulder_vertices,
            height_cm,
            axis=axis,
            joints3d=shoulder_joints3d,
        )
        sh_cm = shoulder_width_from_landmarks(sh_verts_s, landmarks, axis=axis)
        if sh_cm is not None:
            raw["shoulder width"] = float(sh_cm)
            shoulder_source = "posed_tips"
    girths, profile_meta = measure_girths_canonical_multiview_cm(
        verts_s,
        faces,
        landmarks=landmarks,
        joints_scaled=joints_s,
        side_mask=side_mask,
        height_cm=height_cm,
    )
    raw.update(girths)
    # Girths never include shoulder; re-assert posed tip width if provided.
    if shoulder_source == "posed_tips":
        raw["shoulder width"] = float(raw["shoulder width"])
    ordered_raw = {k: raw.get(k) for k in ALL_KEYS}
    calibrated, cal_meta = apply_calibration(
        ordered_raw, calibration_path=calibration_path
    )
    y_star = profile_meta.get("y_star") or {}
    y_land = profile_meta.get("y_landmark") or {}
    girth_meta = profile_meta.get("girth_meta") or {}
    girth_meta["shoulder width"] = {"source": shoulder_source}
    out = {
        "method": "mesh_slice_hmr2_canon_mv",
        "height_cm": float(height_cm),
        "scale": scale,
        "raw_cm": ordered_raw,
        "measurements_cm": calibrated,
        "calibration": cal_meta,
        "vertices_scaled": verts_s,
        "joints_scaled": joints_s,
        "faces": faces,
        "y_star": {k: float(v) for k, v in y_star.items() if v is not None},
        "y_landmark": {k: float(v) for k, v in y_land.items() if v is not None},
        "posed_profile": profile_meta.get("profile"),
        "side_fusion": bool(profile_meta.get("side_fusion")),
        "girth_meta": girth_meta,
        "order_ok": bool(profile_meta.get("order_ok", True)),
        "fallback_keys": list(profile_meta.get("fallback_keys") or []),
        "shoulder_source": shoulder_source,
    }
    if profile_meta.get("y_crotch") is not None:
        out["y_crotch"] = float(profile_meta["y_crotch"])
    if profile_meta.get("y_waist_min") is not None:
        out["y_waist_min"] = float(profile_meta["y_waist_min"])
    if profile_meta.get("y_waist_photo") is not None:
        out["y_waist_photo"] = float(profile_meta["y_waist_photo"])
    if profile_meta.get("y_waist_apparel") is not None:
        out["y_waist_apparel"] = float(profile_meta["y_waist_apparel"])
    if profile_meta.get("waist_source") is not None:
        out["waist_source"] = profile_meta["waist_source"]
    if profile_meta.get("y_armpit") is not None:
        out["y_armpit"] = float(profile_meta["y_armpit"])
    return out

def load_obj_vertices(obj_path):
    verts = []
    with open(obj_path, "r") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.strip().split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64)
