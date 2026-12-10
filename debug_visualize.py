"""Opt-in HMR2 pipeline debug dumps (boxes, masks, mesh overlays, rings, hulls).

Does not alter measurement math. Call only when debug_viz=True.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
from datetime import datetime

import cv2
import numpy as np

import mesh_measurements
import person_masks

_RING_COLORS = {
    "waist": (0, 0, 255),       # red (BGR for images; RGB swapped for OBJ)
    "waist_apparel": (0, 255, 255),  # yellow — landmark / apparel waist
    "belly": (0, 165, 255),
    "chest": (0, 255, 0),
    "hips": (255, 0, 0),
    "neck": (255, 255, 0),
    "thigh": (255, 0, 255),
    "wrist": (128, 0, 255),
    "ankle": (0, 255, 255),
    "shoulder width": (0, 128, 255),
}


def make_run_dir(root="debug_viz"):
    """Create debug_viz/run_YYYYMMDD_HHMMSS and return absolute path."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(root, "run_%s" % stamp)
    os.makedirs(path, exist_ok=True)
    return os.path.abspath(path)


def _save_bgr(path, img):
    cv2.imwrite(path, img)


def _box_from_pred(pred):
    """Axis-aligned square approx from HMR2 box_center / box_size."""
    cx, cy = float(pred["box_center"][0]), float(pred["box_center"][1])
    bs = float(pred["box_size"])
    x1 = int(round(cx - bs * 0.5))
    y1 = int(round(cy - bs * 0.5))
    x2 = int(round(cx + bs * 0.5))
    y2 = int(round(cy + bs * 0.5))
    return x1, y1, x2, y2


def _draw_box(img_bgr, pred, color=(0, 255, 0)):
    out = img_bgr.copy()
    x1, y1, x2, y2 = _box_from_pred(pred)
    h, w = out.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return out


def _overlay_mask(img_bgr, mask, color=(0, 0, 255), alpha=0.45):
    out = img_bgr.copy().astype(np.float32)
    m = np.asarray(mask).astype(bool)
    if m.shape[:2] != out.shape[:2]:
        m = cv2.resize(
            m.astype(np.uint8),
            (out.shape[1], out.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    tint = np.zeros_like(out)
    tint[m] = color
    out[m] = (1.0 - alpha) * out[m] + alpha * tint[m]
    return np.clip(out, 0, 255).astype(np.uint8)


def _crop_mask_to_hmr(mask_hw, box_center, box_size, image_size):
    from hmr2.datasets.utils import generate_image_patch_cv2

    mask = np.asarray(mask_hw, dtype=np.float32)
    mask3 = np.stack([mask, mask, mask], axis=-1)
    cx, cy = float(box_center[0]), float(box_center[1])
    bs = float(box_size)
    patch, _ = generate_image_patch_cv2(
        mask3, cx, cy, bs, bs, image_size, image_size, False, 1.0, 0,
        border_mode=cv2.BORDER_CONSTANT,
    )
    return (patch[:, :, 0] > 0.5).astype(np.float32)


def _crop_rgb(img_bgr, pred, image_size):
    from hmr2.datasets.utils import generate_image_patch_cv2

    cx, cy = float(pred["box_center"][0]), float(pred["box_center"][1])
    bs = float(pred["box_size"])
    patch, _ = generate_image_patch_cv2(
        img_bgr, cx, cy, bs, bs, image_size, image_size, False, 1.0, 0,
        border_mode=cv2.BORDER_CONSTANT,
    )
    return patch


def _project_verts_crop(verts, cam_t, focal_length, image_size):
    import torch
    from hmr2.utils.geometry import perspective_projection

    v = torch.as_tensor(np.asarray(verts), dtype=torch.float32)
    if v.ndim == 2:
        v = v.unsqueeze(0)
    cam = torch.as_tensor(np.asarray(cam_t), dtype=torch.float32)
    if cam.ndim == 1:
        cam = cam.unsqueeze(0)
    fl = np.asarray(focal_length, dtype=np.float64).reshape(-1)
    if fl.size == 1:
        fl_t = torch.tensor([[float(fl[0]), float(fl[0])]], dtype=torch.float32)
    elif fl.size >= 2:
        fl_t = torch.tensor([[float(fl[0]), float(fl[1])]], dtype=torch.float32)
    else:
        fl_t = torch.tensor([[float(image_size), float(image_size)]], dtype=torch.float32)
    center = torch.tensor([[image_size * 0.5, image_size * 0.5]], dtype=torch.float32)
    return perspective_projection(
        v, translation=cam, focal_length=fl_t, camera_center=center
    )[0].detach().cpu().numpy()


def _draw_projected_mesh(crop_bgr, verts_2d, color=(0, 255, 255), step=8):
    out = crop_bgr.copy()
    h, w = out.shape[:2]
    pts = np.asarray(verts_2d)
    for i in range(0, pts.shape[0], int(step)):
        x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(out, (x, y), 1, color, -1)
    return out


def _write_obj(path, vertices, faces=None, colors=None):
    """Write OBJ; optional per-vertex RGB in 0..1 as 'v x y z r g b'."""
    verts = np.asarray(vertices, dtype=np.float64)
    with open(path, "w") as fp:
        for i, v in enumerate(verts):
            if colors is not None:
                c = colors[i]
                fp.write(
                    "v %f %f %f %f %f %f\n"
                    % (v[0], v[1], v[2], c[0], c[1], c[2])
                )
            else:
                fp.write("v %f %f %f\n" % (v[0], v[1], v[2]))
        if faces is not None:
            for f in np.asarray(faces):
                fp.write("f %d %d %d\n" % (int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1))


def _write_obj_polylines(path, loops_rgb):
    """Write closed polylines as OBJ vertices + ``l`` lines.

    ``loops_rgb``: list of (Nx3 verts, rgb tuple in 0..1).
    """
    with open(path, "w") as fp:
        base = 1
        for loop, rgb in loops_rgb:
            pts = np.asarray(loop, dtype=np.float64)
            if pts.shape[0] < 3:
                continue
            n = pts.shape[0]
            for v in pts:
                fp.write(
                    "v %f %f %f %f %f %f\n"
                    % (v[0], v[1], v[2], rgb[0], rgb[1], rgb[2])
                )
            # Closed line loop
            idxs = [str(base + i) for i in range(n)]
            idxs.append(str(base))
            fp.write("l %s\n" % " ".join(idxs))
            base += n


def _hull_polyline_3d(loop, axis=1):
    """Convex-hull outline of a planar loop (same curve as hull_perimeter)."""
    from scipy.spatial import ConvexHull

    loop = np.asarray(loop, dtype=np.float64)
    if loop.shape[0] < 3:
        return None
    other = [i for i in range(3) if i != int(axis)]
    p2 = loop[:, other]
    try:
        h = ConvexHull(p2)
    except Exception:
        return None
    # Ordered hull vertices in 2D; lift back to 3D at mean axis height.
    q2 = p2[h.vertices]
    y = float(np.mean(loop[:, int(axis)]))
    out = np.zeros((q2.shape[0], 3), dtype=np.float64)
    out[:, int(axis)] = y
    out[:, other[0]] = q2[:, 0]
    out[:, other[1]] = q2[:, 1]
    return out


def _ellipse_polyline_3d(y, center_xz, half_width_m, half_depth_m, axis=1, n=64):
    """Axis-aligned ellipse in the horizontal plane at height ``y``."""
    a = abs(float(half_width_m))
    b = abs(float(half_depth_m))
    if a <= 0.0 or b <= 0.0:
        return None
    other = [i for i in range(3) if i != int(axis)]
    cx, cz = float(center_xz[0]), float(center_xz[1])
    ts = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    out = np.zeros((int(n), 3), dtype=np.float64)
    out[:, int(axis)] = float(y)
    out[:, other[0]] = cx + a * np.cos(ts)
    out[:, other[1]] = cz + b * np.sin(ts)
    return out


def _bgr_to_obj_rgb(bgr):
    b, g, r = bgr
    return (r / 255.0, g / 255.0, b / 255.0)


def _hull_image(pts2, size=512, margin=0.1):
    """Draw 2D ConvexHull polyline for a landmark ring."""
    from scipy.spatial import ConvexHull

    pts2 = np.asarray(pts2, dtype=np.float64)
    canvas = np.ones((size, size, 3), dtype=np.uint8) * 255
    if pts2.shape[0] < 3:
        return canvas
    try:
        hull = ConvexHull(pts2)
    except Exception:
        return canvas
    mn = pts2.min(axis=0)
    mx = pts2.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)
    pad = span * margin
    mn = mn - pad
    mx = mx + pad
    span = np.maximum(mx - mn, 1e-6)

    def to_px(p):
        u = (p[0] - mn[0]) / span[0]
        v = (p[1] - mn[1]) / span[1]
        x = int(round(u * (size - 1)))
        y = int(round((1.0 - v) * (size - 1)))
        return x, y

    for simplex in hull.simplices:
        p0 = to_px(pts2[simplex[0]])
        p1 = to_px(pts2[simplex[1]])
        cv2.line(canvas, p0, p1, (0, 0, 255), 2)
    for p in pts2:
        cv2.circle(canvas, to_px(p), 3, (255, 0, 0), -1)
    return canvas


def dump_run(
    out_dir,
    front_img,
    height_cm,
    front_pred,
    side_img=None,
    side_pred=None,
    fitted=None,
    rebuilt=None,
    method=None,
):
    """Dump all debug checkpoints into out_dir. Returns index dict."""
    os.makedirs(out_dir, exist_ok=True)
    index = {"dir": out_dir, "files": {}, "method": method, "height_cm": float(height_cm)}
    image_size = int(front_pred.get("image_size") or 256)

    # 01 inputs
    p = os.path.join(out_dir, "01_input_front.jpg")
    _save_bgr(p, front_img)
    index["files"]["01_input_front"] = p
    if side_img is not None:
        p = os.path.join(out_dir, "01_input_side.jpg")
        _save_bgr(p, side_img)
        index["files"]["01_input_side"] = p

    # 02 YOLO boxes
    p = os.path.join(out_dir, "02_yolo_box_front.jpg")
    _save_bgr(p, _draw_box(front_img, front_pred))
    index["files"]["02_yolo_box_front"] = p
    if side_img is not None and side_pred is not None:
        p = os.path.join(out_dir, "02_yolo_box_side.jpg")
        _save_bgr(p, _draw_box(side_img, side_pred))
        index["files"]["02_yolo_box_side"] = p

    # 03 full masks
    mask_f = person_masks.mask_person(front_img)
    p = os.path.join(out_dir, "03_mask_full_front.jpg")
    _save_bgr(p, _overlay_mask(front_img, mask_f))
    index["files"]["03_mask_full_front"] = p
    index["mask_coverage_front"] = person_masks.mask_coverage(mask_f)
    mask_s = None
    if side_img is not None:
        mask_s = person_masks.mask_person(side_img)
        p = os.path.join(out_dir, "03_mask_full_side.jpg")
        _save_bgr(p, _overlay_mask(side_img, mask_s))
        index["files"]["03_mask_full_side"] = p
        index["mask_coverage_side"] = person_masks.mask_coverage(mask_s)

    # 04 cropped masks
    crop_f = _crop_mask_to_hmr(
        mask_f, front_pred["box_center"], front_pred["box_size"], image_size
    )
    crop_rgb_f = _crop_rgb(front_img, front_pred, image_size)
    p = os.path.join(out_dir, "04_mask_crop_front.jpg")
    _save_bgr(p, _overlay_mask(crop_rgb_f, crop_f))
    index["files"]["04_mask_crop_front"] = p
    if side_img is not None and side_pred is not None and mask_s is not None:
        crop_s = _crop_mask_to_hmr(
            mask_s, side_pred["box_center"], side_pred["box_size"], image_size
        )
        crop_rgb_s = _crop_rgb(side_img, side_pred, image_size)
        p = os.path.join(out_dir, "04_mask_crop_side.jpg")
        _save_bgr(p, _overlay_mask(crop_rgb_s, crop_s))
        index["files"]["04_mask_crop_side"] = p

    # 05 pre-fit mesh overlays (crop space)
    try:
        fl_f = front_pred.get("focal_length")
        if fl_f is None:
            fl_f = float(image_size)
        v2d = _project_verts_crop(
            front_pred["vertices"], front_pred["pred_cam_t"], fl_f, image_size
        )
        p = os.path.join(out_dir, "05_mesh_pre_front.jpg")
        _save_bgr(p, _draw_projected_mesh(crop_rgb_f, v2d, color=(0, 255, 255)))
        index["files"]["05_mesh_pre_front"] = p
        if side_img is not None and side_pred is not None:
            fl_s = side_pred.get("focal_length")
            if fl_s is None:
                fl_s = float(image_size)
            v2d_s = _project_verts_crop(
                side_pred["vertices"], side_pred["pred_cam_t"], fl_s, image_size
            )
            crop_rgb_s = _crop_rgb(side_img, side_pred, image_size)
            p = os.path.join(out_dir, "05_mesh_pre_side.jpg")
            _save_bgr(p, _draw_projected_mesh(crop_rgb_s, v2d_s, color=(0, 255, 255)))
            index["files"]["05_mesh_pre_side"] = p
    except Exception as exc:
        index["warn_pre_mesh"] = str(exc)

    # 06 post-fit mesh overlays
    try:
        import hmr2_backend

        if rebuilt is not None and fitted is not None:
            cam_f = fitted.get("pred_cam_t_front", front_pred.get("pred_cam_t"))
            fl_f = front_pred.get("focal_length", float(image_size))
            # Path C measure mesh is identity; silhouette overlay must use posed
            # rebuild(β*, θ_front) so 06_* matches the person (not upside-down).
            front_overlay_verts = rebuilt["vertices"]
            if method == "mesh_slice_hmr2_canon_mv" and fitted.get("betas") is not None:
                posed_front = hmr2_backend.rebuild_mesh(
                    fitted["betas"],
                    front_pred["global_orient"],
                    front_pred["body_pose"],
                )
                front_overlay_verts = posed_front["vertices"]
            v2d = _project_verts_crop(front_overlay_verts, cam_f, fl_f, image_size)
            p = os.path.join(out_dir, "06_mesh_post_front.jpg")
            _save_bgr(p, _draw_projected_mesh(crop_rgb_f, v2d, color=(0, 165, 255)))
            index["files"]["06_mesh_post_front"] = p
            if (
                side_img is not None
                and side_pred is not None
                and fitted.get("global_orient_side") is not None
            ):
                side_mesh = hmr2_backend.rebuild_mesh(
                    fitted["betas"],
                    fitted["global_orient_side"],
                    fitted["body_pose_side"],
                )
                cam_s = fitted.get("pred_cam_t_side", side_pred.get("pred_cam_t"))
                fl_s = side_pred.get("focal_length", float(image_size))
                v2d_s = _project_verts_crop(
                    side_mesh["vertices"], cam_s, fl_s, image_size
                )
                crop_rgb_s = _crop_rgb(side_img, side_pred, image_size)
                p = os.path.join(out_dir, "06_mesh_post_side.jpg")
                _save_bgr(
                    p, _draw_projected_mesh(crop_rgb_s, v2d_s, color=(0, 165, 255))
                )
                index["files"]["06_mesh_post_side"] = p
        elif rebuilt is not None:
            # front-only / beta_avg: overlay rebuilt on front crop
            fl_f = front_pred.get("focal_length", float(image_size))
            v2d = _project_verts_crop(
                rebuilt["vertices"], front_pred["pred_cam_t"], fl_f, image_size
            )
            p = os.path.join(out_dir, "06_mesh_post_front.jpg")
            _save_bgr(p, _draw_projected_mesh(crop_rgb_f, v2d, color=(0, 165, 255)))
            index["files"]["06_mesh_post_front"] = p
    except Exception as exc:
        index["warn_post_mesh"] = str(exc)

    # Measurement mesh verts (unscaled rebuilt, or front)
    meas_verts = None
    meas_faces = None
    meas_joints = None
    if rebuilt is not None:
        meas_verts = np.asarray(rebuilt["vertices"], dtype=np.float64)
        meas_faces = rebuilt.get("faces")
        meas_joints = rebuilt.get("joints3d")
    else:
        meas_verts = np.asarray(front_pred["vertices"], dtype=np.float64)
        meas_faces = front_pred.get("faces")
        meas_joints = front_pred.get("joints3d")

    # 07 final mesh copy (unscaled metres — HMR2 native)
    p = os.path.join(out_dir, "07_final_mesh.obj")
    _write_obj(p, meas_verts, faces=meas_faces)
    index["files"]["07_final_mesh"] = p

    # Scale for rings / hulls / lengths (same as measurement path)
    landmarks = mesh_measurements.load_landmarks()
    axis = mesh_measurements._axis_index(landmarks.get("axis", 1))
    verts_s, joints_s, scale = mesh_measurements.scale_to_height(
        meas_verts, height_cm, axis=axis, joints3d=meas_joints
    )
    index["scale"] = float(scale)

    # Overlay partner for 08b/08c (same height-scaled space as measurement loops).
    p = os.path.join(out_dir, "07_final_mesh_scaled.obj")
    _write_obj(p, verts_s, faces=meas_faces)
    index["files"]["07_final_mesh_scaled"] = p

    # 08 colored landmark rings on scaled mesh.
    # Path C measures plane loops (08b), not these rings — demote filename.
    colors = np.tile(np.array([[0.7, 0.7, 0.7]]), (verts_s.shape[0], 1))
    for key, bgr in _RING_COLORS.items():
        spec = landmarks.get(key) or landmarks.get(key.replace(" ", "_"))
        if not isinstance(spec, dict) or "vertex_ids" not in spec:
            continue
        rgb = _bgr_to_obj_rgb(bgr)
        for vid in spec["vertex_ids"]:
            i = int(vid)
            if 0 <= i < colors.shape[0]:
                colors[i] = rgb
    if method == "mesh_slice_hmr2_canon_mv":
        p = os.path.join(out_dir, "08_landmark_rings_unused.obj")
        _write_obj(p, verts_s, faces=meas_faces, colors=colors)
        index["files"]["08_landmark_rings_unused"] = p
        index["landmark_rings_for_cm"] = False
    else:
        p = os.path.join(out_dir, "08_rings_scaled.obj")
        _write_obj(p, verts_s, faces=meas_faces, colors=colors)
        index["files"]["08_rings_scaled"] = p

    # 09 hull slices
    other = [i for i in range(3) if i != axis]
    for key in mesh_measurements.GIRTH_KEYS:
        spec = landmarks.get(key)
        if not isinstance(spec, dict) or "vertex_ids" not in spec:
            continue
        ids = [int(i) for i in spec["vertex_ids"] if 0 <= int(i) < verts_s.shape[0]]
        if len(ids) < 3:
            continue
        ring = verts_s[ids][:, other]
        p = os.path.join(out_dir, "09_hull_%s.png" % key.replace(" ", "_"))
        _save_bgr(p, _hull_image(ring))
        index["files"]["09_hull_%s" % key] = p

    # 10 length markers OBJ (shoulder verts + arm joints)
    marker_verts = []
    marker_colors = []
    sh = landmarks.get("shoulder_width") or landmarks.get("shoulder width")
    if isinstance(sh, dict) and "vertex_ids" in sh:
        for vid in sh["vertex_ids"]:
            i = int(vid)
            if 0 <= i < verts_s.shape[0]:
                marker_verts.append(verts_s[i])
                marker_colors.append(_bgr_to_obj_rgb((0, 128, 255)))
    if joints_s is not None:
        j = np.asarray(joints_s, dtype=np.float64)
        # COCO+ arm chain indices used by mesh_measurements
        for idx, col in (
            (8, (0, 255, 0)),
            (7, (0, 255, 0)),
            (6, (0, 255, 0)),
            (9, (255, 0, 0)),
            (10, (255, 0, 0)),
            (11, (255, 0, 0)),
        ):
            if idx < j.shape[0]:
                marker_verts.append(j[idx])
                marker_colors.append(_bgr_to_obj_rgb(col))
    p = os.path.join(out_dir, "10_lengths_joints.obj")
    if marker_verts:
        _write_obj(
            p,
            np.asarray(marker_verts, dtype=np.float64),
            faces=None,
            colors=np.asarray(marker_colors, dtype=np.float64),
        )
    else:
        _write_obj(p, verts_s[:1], faces=None)
    index["files"]["10_lengths_joints"] = p

    if fitted is not None:
        index["fallback"] = fitted.get("fallback")
        index["fit_steps"] = fitted.get("fit_steps")
        index["side_mode"] = fitted.get("side_mode")

    # DISABLED: not part of HMR2 canonical_multiview product path (Path B viz)
    if False and method == "mesh_slice_hmr2_path_b" and fitted is not None:
        index["measure_mode"] = "path_b"
        for key in (
            "d_beta",
            "body_pose_side_so3_err",
            "body_pose_side_det_min",
            "body_pose_side_det_max",
            "global_orient_side_so3_err",
            "global_orient_side_det_min",
            "global_orient_side_det_max",
        ):
            if fitted.get(key) is not None:
                index[key] = fitted.get(key)
        try:
            import hmr2_backend

            if (
                fitted.get("betas") is not None
                and fitted.get("global_orient_side") is not None
                and fitted.get("body_pose_side") is not None
            ):
                side_fit = hmr2_backend.rebuild_mesh(
                    fitted["betas"],
                    fitted["global_orient_side"],
                    fitted["body_pose_side"],
                )
                p = os.path.join(out_dir, "07b_fit_side_pose_mesh.obj")
                _write_obj(
                    p,
                    np.asarray(side_fit["vertices"], dtype=np.float64),
                    faces=side_fit.get("faces"),
                )
                index["files"]["07b_fit_side_pose_mesh"] = p
        except Exception as exc:
            index["warn_path_b_side_mesh"] = str(exc)

    # DISABLED: not part of HMR2 canonical_multiview product path (posed_plane_slice viz)
    if False and method == "mesh_slice_hmr2_posed_plane":
        index["measure_mode"] = "posed_plane_slice"
        try:
            import canonical_measure as cm

            faces_arr = None
            if meas_faces is not None:
                faces_arr = np.asarray(meas_faces, dtype=np.int64)
            if faces_arr is not None and faces_arr.size > 0:
                meta = mesh_measurements.compute_posed_profile_ystar(
                    verts_s,
                    faces_arr,
                    landmarks=landmarks,
                    joints_scaled=joints_s,
                )
                y_star = meta.get("y_star") or {}
                y_land = meta.get("y_landmark") or {}
                torso_xz = meta["torso_xz"]
                axis_m = int(meta["axis"])
                other = [i for i in range(3) if i != axis_m]
                index["y_star"] = {
                    k: float(v) for k, v in y_star.items() if v is not None
                }
                index["y_landmark"] = {
                    k: float(v) for k, v in y_land.items() if v is not None
                }
                if meta.get("y_crotch") is not None:
                    index["y_crotch"] = float(meta["y_crotch"])
                if meta.get("y_waist_min") is not None:
                    index["y_waist_min"] = float(meta["y_waist_min"])
                profile = meta.get("profile")
                if profile is not None:
                    p_csv = os.path.join(out_dir, "posed_profile.csv")
                    cm.dump_torso_profile_csv(p_csv, profile)
                    index["files"]["posed_profile"] = p_csv

                loops_rgb = []
                for key in mesh_measurements.GIRTH_KEYS:
                    spec = landmarks.get(key)
                    if not isinstance(spec, dict) or "vertex_ids" not in spec:
                        continue
                    ids = [
                        int(i)
                        for i in spec["vertex_ids"]
                        if 0 <= int(i) < verts_s.shape[0]
                    ]
                    if len(ids) < 3:
                        continue
                    ring = verts_s[ids]
                    y0 = y_star.get(key)
                    if y0 is None:
                        y0 = float(np.mean(ring[:, axis_m]))
                    if key in mesh_measurements._LIMB_GIRTH_KEYS:
                        center_xz = (
                            float(ring[:, other[0]].mean()),
                            float(ring[:, other[1]].mean()),
                        )
                        prefer_torso = False
                    else:
                        center_xz = torso_xz
                        prefer_torso = True
                    loops = cm.slice_loops(
                        verts_s, faces_arr, float(y0), axis=axis_m
                    )
                    if prefer_torso:
                        lp = cm.torso_loop(loops, center_xz, axis=axis_m)
                    else:
                        lp = cm.nearest_loop(loops, center_xz, axis=axis_m)
                    if lp is None or lp.shape[0] < 3:
                        continue
                    bgr = _RING_COLORS.get(key, (0, 0, 255))
                    loops_rgb.append((lp, _bgr_to_obj_rgb(bgr)))
                if loops_rgb:
                    p = os.path.join(out_dir, "08b_plane_loops_scaled.obj")
                    _write_obj_polylines(p, loops_rgb)
                    index["files"]["08b_plane_loops_scaled"] = p
        except Exception as exc:
            index["warn_posed_plane_loops"] = str(exc)

    # canonical_multiview (Path C): anatomical Y* + measure-identity loops.
    if method == "mesh_slice_hmr2_canon_mv":
        index["measure_mode"] = "canonical_multiview"
        index["measurement_loops"] = "08c_measure_loops_scaled"
        index["overlay_mesh"] = "07_final_mesh_scaled"
        index["landmark_rings_for_cm"] = False
        index["path_c_hull_png_for_cm"] = False
        if fitted is not None:
            for key in (
                "d_beta",
                "d_beta_init",
                "beta_init",
                "sil_outside_0",
                "sil_outside_N",
            ):
                if fitted.get(key) is not None:
                    val = fitted.get(key)
                    if hasattr(val, "tolist"):
                        index[key] = val.tolist()
                    else:
                        index[key] = val
        try:
            import canonical_measure as cm

            faces_arr = None
            if meas_faces is not None:
                faces_arr = np.asarray(meas_faces, dtype=np.int64)
            if faces_arr is not None and faces_arr.size > 0:
                girths, meta = mesh_measurements.measure_girths_canonical_multiview_cm(
                    verts_s,
                    faces_arr,
                    landmarks=landmarks,
                    joints_scaled=joints_s,
                    side_mask=mask_s,
                    height_cm=height_cm,
                )
                y_star = meta.get("y_star") or {}
                y_land = meta.get("y_landmark") or {}
                girth_meta = meta.get("girth_meta") or {}
                torso_xz = meta["torso_xz"]
                axis_m = int(meta["axis"])
                other = [i for i in range(3) if i != axis_m]
                index["y_star"] = {
                    k: float(v) for k, v in y_star.items() if v is not None
                }
                index["y_landmark"] = {
                    k: float(v) for k, v in y_land.items() if v is not None
                }
                index["girth_meta"] = {
                    k: dict(v) for k, v in girth_meta.items() if isinstance(v, dict)
                }
                index["side_fusion"] = bool(meta.get("side_fusion"))
                index["girths_cm"] = {
                    k: (float(v) if v is not None else None) for k, v in girths.items()
                }
                if meta.get("y_crotch") is not None:
                    index["y_crotch"] = float(meta["y_crotch"])
                if meta.get("y_waist_min") is not None:
                    index["y_waist_min"] = float(meta["y_waist_min"])
                if meta.get("y_waist_photo") is not None:
                    index["y_waist_photo"] = float(meta["y_waist_photo"])
                if meta.get("y_waist_apparel") is not None:
                    index["y_waist_apparel"] = float(meta["y_waist_apparel"])
                if meta.get("waist_source") is not None:
                    index["waist_source"] = meta["waist_source"]
                if meta.get("y_armpit") is not None:
                    index["y_armpit"] = float(meta["y_armpit"])
                index["order_ok"] = bool(meta.get("order_ok", True))
                index["fallback_keys"] = list(meta.get("fallback_keys") or [])
                profile = meta.get("profile")
                if profile is not None:
                    p_csv = os.path.join(out_dir, "canonical_mv_profile.csv")
                    cm.dump_torso_profile_csv(p_csv, profile)
                    index["files"]["canonical_mv_profile"] = p_csv
                    y_chest = y_star.get("chest")
                    if y_chest is not None and len(profile) > 0:
                        ys = np.asarray(profile[:, 0], dtype=np.float64)
                        i_near = int(np.argmin(np.abs(ys - float(y_chest))))
                        row = profile[i_near]
                        if np.isfinite(row[1]):
                            index["chest_mesh_perim_cm"] = float(row[1] * 100.0)
                        if np.isfinite(row[2]):
                            index["chest_mesh_width"] = float(row[2])
                        if np.isfinite(row[3]):
                            index["chest_mesh_depth"] = float(row[3])
                        index["chest_profile_y"] = float(row[0])
                        chest_meta = girth_meta.get("chest") or {}
                        if chest_meta.get("mask_depth_cm") is not None:
                            index["chest_mask_depth_cm"] = float(
                                chest_meta["mask_depth_cm"]
                            )
                            index["chest_mask_depth"] = (
                                float(chest_meta["mask_depth_cm"]) / 100.0
                            )
                        if chest_meta.get("mesh_depth_cm") is not None:
                            index["chest_mesh_depth_cm"] = float(
                                chest_meta["mesh_depth_cm"]
                            )
                        if chest_meta.get("depth_cm") is not None:
                            index["chest_fuse_depth_cm"] = float(chest_meta["depth_cm"])
                        if chest_meta.get("plane_hull_cm") is not None:
                            index["chest_plane_hull_cm"] = float(
                                chest_meta["plane_hull_cm"]
                            )
                        if chest_meta.get("source") is not None:
                            index["chest_girth_source"] = chest_meta["source"]
                        if girths.get("chest") is not None:
                            index["chest_girth_cm"] = float(girths["chest"])

                loops_raw = []
                loops_measure = []

                def _append_loop_at_y(key, y0, prefer_torso, center_xz):
                    gmeta = girth_meta.get(key) or {}
                    source = gmeta.get("source", "plane")
                    loops = cm.slice_loops(
                        verts_s, faces_arr, float(y0), axis=axis_m
                    )
                    if prefer_torso:
                        lp = cm.torso_loop(loops, center_xz, axis=axis_m)
                    else:
                        lp = cm.nearest_loop(loops, center_xz, axis=axis_m)
                    bgr = _RING_COLORS.get(key, (0, 0, 255))
                    rgb = _bgr_to_obj_rgb(bgr)
                    if lp is None or lp.shape[0] < 3:
                        return
                    loops_raw.append((lp, rgb))
                    if source == "ellipse_side":
                        w_cm = gmeta.get("width_cm")
                        d_cm = gmeta.get("depth_cm")
                        if w_cm is not None and d_cm is not None:
                            ell = _ellipse_polyline_3d(
                                float(y0),
                                torso_xz,
                                0.5 * float(w_cm) / 100.0,
                                0.5 * float(d_cm) / 100.0,
                                axis=axis_m,
                            )
                            if ell is not None:
                                loops_measure.append((ell, rgb))
                                return
                        hull = _hull_polyline_3d(lp, axis=axis_m)
                        loops_measure.append(
                            (hull if hull is not None else lp, rgb)
                        )
                    else:
                        hull = _hull_polyline_3d(lp, axis=axis_m)
                        loops_measure.append(
                            (hull if hull is not None else lp, rgb)
                        )

                for key in mesh_measurements.GIRTH_KEYS:
                    spec = landmarks.get(key)
                    if not isinstance(spec, dict) or "vertex_ids" not in spec:
                        continue
                    ids = [
                        int(i)
                        for i in spec["vertex_ids"]
                        if 0 <= int(i) < verts_s.shape[0]
                    ]
                    if len(ids) < 3:
                        continue
                    ring = verts_s[ids]
                    y0 = y_star.get(key)
                    if y0 is None:
                        y0 = float(np.mean(ring[:, axis_m]))
                    if key in mesh_measurements._LIMB_GIRTH_KEYS:
                        center_xz = (
                            float(ring[:, other[0]].mean()),
                            float(ring[:, other[1]].mean()),
                        )
                        prefer_torso = False
                    else:
                        center_xz = torso_xz
                        prefer_torso = True
                    _append_loop_at_y(key, y0, prefer_torso, center_xz)
                # Apparel waist loop at landmark Y (yellow).
                y_ap = girth_meta.get("waist_apparel", {}).get("y")
                if y_ap is None:
                    y_ap = meta.get("y_waist_apparel")
                if y_ap is None:
                    y_ap = y_land.get("waist")
                if y_ap is not None and girth_meta.get("waist_apparel"):
                    _append_loop_at_y(
                        "waist_apparel", float(y_ap), True, torso_xz
                    )
                if loops_raw:
                    p = os.path.join(out_dir, "08b_plane_loops_scaled.obj")
                    _write_obj_polylines(p, loops_raw)
                    index["files"]["08b_plane_loops_scaled"] = p
                if loops_measure:
                    p = os.path.join(out_dir, "08c_measure_loops_scaled.obj")
                    _write_obj_polylines(p, loops_measure)
                    index["files"]["08c_measure_loops_scaled"] = p
        except Exception as exc:
            index["warn_canonical_mv_loops"] = str(exc)

    idx_path = os.path.join(out_dir, "index.json")
    with open(idx_path, "w") as fh:
        json.dump(index, fh, indent=2)
    index["files"]["index"] = idx_path
    print("Wrote debug visualization to %s" % out_dir)
    return index
