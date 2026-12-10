"""Extract body measurements from HMR SMPL vertices.
Default path: mesh plane-slice girths + joint landmark lengths
(see mesh_measurements.py). Legacy customBodyPoints polylines remain
available via extract_measurements(..., legacy_cp=True) for A/B only.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import json
import os
import sys
import numpy as np
import mesh_measurements
import utils
DATA_DIR = "data"
_LAST_RUN_JSON = "hmr_last_run.json"
def convert_cp():
    """Load legacy control points from customBodyPoints.txt."""
    f = open(os.path.join(DATA_DIR, "customBodyPoints.txt"), "r")
    tmplist = []
    cp = []
    for line in f:
        if "#" in line:
            if len(tmplist) != 0:
                cp.append(tmplist)
                tmplist = []
        elif len(line.split()) == 1:
            continue
        else:
            tmplist.append(list(map(float, line.strip().split())))
    cp.append(tmplist)
    f.close()
    return cp

def calc_measure(cp, vertex, height):
    """Legacy polyline path lengths (includes historical fudge factors)."""
    measure_list = []
    for measure in cp:
        length = 0.0
        p2 = vertex[int(measure[0][1]), :]
        for i in range(0, len(measure)):
            p1 = p2
            if measure[i][0] == 1:
                p2 = vertex[int(measure[i][1]), :]
            elif measure[i][0] == 2:
                p2 = (
                    vertex[int(measure[i][1]), :] * measure[i][3]
                    + vertex[int(measure[i][2]), :] * measure[i][4]
                )
            else:
                p2 = (
                    vertex[int(measure[i][1]), :] * measure[i][4]
                    + vertex[int(measure[i][2]), :] * measure[i][5]
                    + vertex[int(measure[i][3]), :] * measure[i][6]
                )
            length += np.sqrt(np.sum((p1 - p2) ** 2.0))
        measure_list.append(length * 100)
    measure_list = float(height) * (measure_list / measure_list[0])
    # Historical upstream corrections — only used when legacy_cp=True.
    measure_list[8] = measure_list[8] * 0.36
    measure_list[3] = measure_list[3] * 0.6927
    return np.array(measure_list).reshape(utils.M_NUM, 1)

def _save_obj(vertices, obj_mesh_name="test.obj", faces=None):
    if faces is None:
        face_path = "./src/tf_smpl/smpl_faces.npy"
        faces = np.load(face_path)
    else:
        faces = np.asarray(faces)
    with open(obj_mesh_name, "w") as fp:
        for v in vertices:
            fp.write("v %f %f %f\n" % (v[0], v[1], v[2]))
        for f in faces:
            fp.write("f %d %d %d\n" % (f[0] + 1, f[1] + 1, f[2] + 1))
    print("Model Saved...")

def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value

def _write_last_run(payload, path=_LAST_RUN_JSON):
    serializable = _jsonable(payload)
    with open(path, "w") as fh:
        json.dump(serializable, fh, indent=2)
    print("Wrote %s" % path)

def extract_measurements(
    height,
    vertices,
    joints3d=None,
    legacy_cp=False,
    method=None,
    faces=None,
    backend=None,
    extra_meta=None,
    canonical=False,
    plane_slice=False,
    side_mask=None,
    canonical_multiview=False,
    shoulder_vertices=None,
    shoulder_joints3d=None,
):
    """Measure body from SMPL vertices; default is mesh_slice method.
    Args:
      method: optional override for hmr_last_run.json method tag
        (e.g. mesh_slice_front_side). Does not change girth math.
      faces: optional Fx3 face index array (HMR2 SMPL faces).
      backend: optional tag e.g. 'hmr1' / 'hmr2'.
      extra_meta: optional dict merged into hmr_last_run.json.
      canonical: if True, use Path A plane-slice measure on identity-pose mesh
        (requires ``faces``).
      plane_slice: if True, posed-mesh plane-slice girths (requires ``faces``);
        mutually exclusive with ``canonical``.
      side_mask: optional HxW person mask for posed_plane_slice / Path C
        side-depth ellipse fusion on torso girths.
      canonical_multiview: if True, Path C anatomical Y* + optional side
        fusion on identity-pose mesh (requires ``faces``); exclusive with
        canonical / plane_slice.
      shoulder_vertices: optional posed mesh verts for Path C shoulder only.
      shoulder_joints3d: optional joints for scaling ``shoulder_vertices``.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    height = float(height)
    if legacy_cp:
        cp = convert_cp()
        measure = calc_measure(cp, vertices, height)
        for i in range(0, utils.M_NUM):
            print("%s: %f" % (utils.M_STR[i], measure[i]))
        _save_obj(vertices, faces=faces)
        payload = {
            "method": method or "legacy_customBodyPoints",
            "height_cm": height,
            "measurements_cm": {
                utils.M_STR[i]: float(measure[i]) for i in range(utils.M_NUM)
            },
            "raw_cm": {
                utils.M_STR[i]: float(measure[i]) for i in range(utils.M_NUM)
            },
            "calibration": {"enabled": False, "applied": {}},
        }
        if backend is not None:
            payload["backend"] = backend
        if extra_meta:
            payload.update(_jsonable(extra_meta))
        _write_last_run(payload)
        return payload

    flags = int(bool(canonical)) + int(bool(plane_slice)) + int(
        bool(canonical_multiview)
    )
    if flags > 1:
        raise ValueError(
            "canonical, plane_slice, and canonical_multiview are mutually exclusive"
        )
    # Product path: Path C canonical_multiview only.
    if canonical_multiview:
        if faces is None:
            raise ValueError("canonical_multiview measure requires faces")
        result = mesh_measurements.measure_all_canonical_multiview(
            vertices,
            faces,
            height_cm=height,
            joints3d=joints3d,
            shoulder_vertices=shoulder_vertices,
            shoulder_joints3d=shoulder_joints3d,
            side_mask=side_mask,
        )
    else:
        # DISABLED: not part of HMR2 canonical_multiview product path
        raise ValueError(
            "Only canonical_multiview measure is enabled; "
            "posed_plane_slice, Path A (canonical), and posed_legacy "
            "measure_all are disabled"
        )
        if False:
            if plane_slice:
                if faces is None:
                    raise ValueError("posed plane_slice measure requires faces")
                result = mesh_measurements.measure_all_posed_plane_slice(
                    vertices,
                    faces,
                    height_cm=height,
                    joints3d=joints3d,
                    side_mask=side_mask,
                )
            elif canonical:
                if faces is None:
                    raise ValueError("canonical Path A measure requires faces")
                result = mesh_measurements.measure_all_canonical(
                    vertices, faces, height_cm=height, joints3d=joints3d
                )
            else:
                result = mesh_measurements.measure_all(
                    vertices, height_cm=height, joints3d=joints3d
                )
        # END DISABLED
    measurements = result["measurements_cm"]
    print_keys = list(utils.M_STR)
    if "waist_apparel" in measurements and "waist_apparel" not in print_keys:
        # Insert after waist when Path C dual-waist is present.
        if "waist" in print_keys:
            i = print_keys.index("waist") + 1
            print_keys.insert(i, "waist_apparel")
        else:
            print_keys.append("waist_apparel")
    for key in print_keys:
        val = measurements.get(key)
        if val is None:
            print("%s: nan" % key)
        else:
            print("%s: %f" % (key, float(val)))

    _save_obj(vertices, faces=faces)
    payload = {
        "method": method if method is not None else result["method"],
        "height_cm": result["height_cm"],
        "scale": result["scale"],
        "measurements_cm": result["measurements_cm"],
        "raw_cm": result["raw_cm"],
        "calibration": result["calibration"],
    }
    if result.get("y_star") is not None:
        payload["y_star"] = result["y_star"]
    if result.get("y_landmark") is not None:
        payload["y_landmark"] = result["y_landmark"]
    if result.get("y_crotch") is not None:
        payload["y_crotch"] = result["y_crotch"]
    if result.get("y_waist_min") is not None:
        payload["y_waist_min"] = result["y_waist_min"]
    if result.get("y_waist_photo") is not None:
        payload["y_waist_photo"] = result["y_waist_photo"]
    if result.get("y_waist_apparel") is not None:
        payload["y_waist_apparel"] = result["y_waist_apparel"]
    if result.get("waist_source") is not None:
        payload["waist_source"] = result["waist_source"]
    if result.get("y_armpit") is not None:
        payload["y_armpit"] = result["y_armpit"]
    if "side_fusion" in result:
        payload["side_fusion"] = bool(result["side_fusion"])
    if result.get("girth_meta"):
        payload["girth_meta"] = result["girth_meta"]
    if "order_ok" in result:
        payload["order_ok"] = bool(result["order_ok"])
    if result.get("fallback_keys") is not None:
        payload["fallback_keys"] = list(result["fallback_keys"])
    if result.get("shoulder_source") is not None:
        payload["shoulder_source"] = result["shoulder_source"]
    if backend is not None:
        payload["backend"] = backend
    if extra_meta:
        payload.update(_jsonable(extra_meta))
    _write_last_run(payload)
    return payload
if __name__ == "__main__":
 # Optional: measure a saved OBJ with height.
 # python extract_measurements.py test.obj 182.88
 if len(sys.argv) >= 3:
    obj_path = sys.argv[1]
    ht = float(sys.argv[2])
    verts = mesh_measurements.load_obj_vertices(obj_path)
    extract_measurements(ht, verts, joints3d=None)