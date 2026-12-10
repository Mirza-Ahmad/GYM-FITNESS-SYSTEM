"""HMR 2.0 (4D-Humans) adapter for body-measurement inference.
Uses Ultralytics YOLO for person boxes (Windows-friendly; Detectron2 is
optional and not required). Returns a stable dict for mesh_measurements.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import os
import os.path as osp
# 4D-Humans resolves CACHE via $HOME/.cache/4DHumans (HOME missing on Windows).
if not os.environ.get("HOME"):
    os.environ["HOME"] = os.environ.get("USERPROFILE", "")
import numpy as np
_REPO_ROOT = osp.dirname(osp.abspath(__file__))
_VENDOR_HMR2 = osp.join(_REPO_ROOT, "vendor", "4D-Humans")
if _VENDOR_HMR2 not in os.sys.path:
    os.sys.path.insert(0, _VENDOR_HMR2)
# Lazy singletons
_MODEL = None
_MODEL_CFG = None
_DEVICE = None
_YOLO = None
def _ensure_imports():
    import torch  # noqa: F401
    from hmr2.models import download_models, load_hmr2, DEFAULT_CHECKPOINT  # noqa: F401
    from hmr2.configs import CACHE_DIR_4DHUMANS  # noqa: F401
    from hmr2.datasets.vitdet_dataset import ViTDetDataset  # noqa: F401
    from hmr2.utils import recursive_to  # noqa: F401

def _device():
    import torch
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE

def load_model(checkpoint_path=None):
    """Load HMR2 once; download checkpoint archive if missing."""
    global _MODEL, _MODEL_CFG
    if _MODEL is not None:
        return _MODEL, _MODEL_CFG
    _ensure_imports()
    import torch
    from hmr2.configs import CACHE_DIR_4DHUMANS
    from hmr2.models import download_models, load_hmr2, DEFAULT_CHECKPOINT, check_smpl_exists
    # Prefer pre-downloaded archive; download_models may fail SSL on some Windows setups.
    ckpt = checkpoint_path or DEFAULT_CHECKPOINT
    if not osp.isfile(ckpt):
        try:
            download_models(CACHE_DIR_4DHUMANS)
        except Exception as exc:
            raise FileNotFoundError(
                "HMR2 checkpoint missing at %s and auto-download failed (%s). "
                "Download https://www.cs.utexas.edu/~pavlakos/4dhumans/hmr2_data.tar.gz "
                "into %%USERPROFILE%%\\.cache\\4DHumans\\ and extract it."
                % (ckpt, exc)
            )
    check_smpl_exists()
    # PyTorch 2.6+ defaults weights_only=True; HMR2 ckpts need full unpickle.
    _orig_torch_load = torch.load
    def _torch_load_compat(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _torch_load_compat
    try:
        model, model_cfg = load_hmr2(ckpt)
    finally:
        torch.load = _orig_torch_load
    model = model.to(_device())
    model.eval()
    _MODEL = model
    _MODEL_CFG = model_cfg
    return _MODEL, _MODEL_CFG               

def _yolo_person_boxes(img_bgr, conf=0.5):
    """Return Nx4 xyxy person boxes via YOLOv8n (largest person first)."""
    global _YOLO
    from ultralytics import YOLO
    if _YOLO is None:
        _YOLO = YOLO("yolov8n.pt")
    results = _YOLO.predict(source=img_bgr, verbose=False, conf=conf, classes=[0])
    boxes = []
    if not results:
        return np.zeros((0, 4), dtype=np.float32)
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    xyxy = r0.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    # Sort by area descending
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = np.argsort(-areas)
    return xyxy[order]

def _smpl_joints_to_cocoplus(joints_hmr2):
    """Map HMR2 joints to COCO+-like array for mesh_measurements lengths.
    HMR2's SMPL wrapper reorders joints to OpenPose body order via joint_map:
      2 RShoulder, 3 RElbow, 4 RWrist, 5 LShoulder, 6 LElbow, 7 LWrist
    COCO+ indices used by mesh_measurements:
      6 RWrist, 7 RElbow, 8 RShoulder, 9 LShoulder, 10 LElbow, 11 LWrist
    """
    j = np.asarray(joints_hmr2, dtype=np.float64)
    out = np.zeros((19, 3), dtype=np.float64)
    if j.shape[0] < 8:
        return out
    out[6] = j[4]   # R wrist
    out[7] = j[3]   # R elbow
    out[8] = j[2]   # R shoulder
    out[9] = j[5]   # L shoulder
    out[10] = j[6]  # L elbow
    out[11] = j[7]  # L wrist
    return out

def _params_to_numpy(pred_smpl_params):
    """Detach HMR2 pred_smpl_params dict to numpy."""
    out = {}
    for k, v in pred_smpl_params.items():
        if hasattr(v, "detach"):
            out[k] = v.detach().cpu().numpy()
        else:
            out[k] = np.asarray(v)
    return out

def predict(img_bgr, person_index=0):
    """Run HMR2 on a BGR image; return stable measurement dict for one person."""
    import torch
    from hmr2.datasets.vitdet_dataset import ViTDetDataset
    from hmr2.utils import recursive_to
    if img_bgr is None or not hasattr(img_bgr, "shape"):
        raise ValueError("img_bgr must be an OpenCV BGR ndarray")
    model, model_cfg = load_model()
    boxes = _yolo_person_boxes(img_bgr)
    if boxes.shape[0] == 0:
        # Fallback: full-frame box
        h, w = img_bgr.shape[:2]
        boxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float32)
        print("[warn] HMR2: no person detected; using full-frame box")
    idx = int(min(max(person_index, 0), boxes.shape[0] - 1))
    box = boxes[idx : idx + 1]
    dataset = ViTDetDataset(model_cfg, img_bgr, box)
    batch = dataset[0]
    # Collate single sample
    batch_t = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            batch_t[k] = torch.from_numpy(v).unsqueeze(0)
        else:
            batch_t[k] = v
    batch_t = recursive_to(batch_t, _device())
    with torch.no_grad():
        out = model(batch_t)
    verts = out["pred_vertices"][0].detach().cpu().numpy().astype(np.float64)
    joints = out["pred_keypoints_3d"][0].detach().cpu().numpy().astype(np.float64)
    params = _params_to_numpy(out["pred_smpl_params"])
    # Squeeze batch dim if present
    for k in list(params.keys()):
        if params[k].ndim >= 1 and params[k].shape[0] == 1:
            params[k] = params[k][0]
    faces = np.asarray(model.smpl.faces, dtype=np.int64)
    betas = np.asarray(params.get("betas"), dtype=np.float64).reshape(-1)[:10]
    pred_cam = out["pred_cam"][0].detach().cpu().numpy().astype(np.float64)
    pred_cam_t = out["pred_cam_t"][0].detach().cpu().numpy().astype(np.float64)
    focal = out["focal_length"][0].detach().cpu().numpy().astype(np.float64)
    box_center = np.asarray(batch.get("box_center"), dtype=np.float64).reshape(2)
    box_size = float(np.asarray(batch.get("box_size")).reshape(-1)[0])
    img_size = np.asarray(batch.get("img_size"), dtype=np.float64).reshape(2)
    return {
        "vertices": verts,
        "joints3d": _smpl_joints_to_cocoplus(joints),
        "joints3d_smpl": joints,
        "betas": betas,
        "global_orient": params.get("global_orient"),
        "body_pose": params.get("body_pose"),
        "faces": faces,
        "pred_smpl_params": params,
        "pred_cam": pred_cam,
        "pred_cam_t": pred_cam_t,
        "focal_length": focal,
        "box_center": box_center,
        "box_size": box_size,
        "img_size": img_size,
        "image_size": int(model_cfg.MODEL.IMAGE_SIZE),
    }

def rebuild_mesh(betas, global_orient, body_pose):
    """Rebuild SMPL mesh from fused shape + front pose (HMR2 SMPL layer)."""
    import torch
    model, _ = load_model()
    device = _device()
    def _as_batch_tensor(x, shape_hint=None):
        t = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        if t.ndim == len(shape_hint) - 1 if shape_hint else False:
            t = t.unsqueeze(0)
        elif t.ndim == 1 and shape_hint is None:
            t = t.unsqueeze(0)
        return t
    betas_t = torch.as_tensor(np.asarray(betas).reshape(1, -1)[:, :10], dtype=torch.float32, device=device)
    go = np.asarray(global_orient)
    bp = np.asarray(body_pose)
    # HMR2 uses rotation matrices (1, 1, 3, 3) / (1, 23, 3, 3) or similar
    go_t = torch.as_tensor(go, dtype=torch.float32, device=device)
    bp_t = torch.as_tensor(bp, dtype=torch.float32, device=device)
    if go_t.ndim == 3:
        go_t = go_t.unsqueeze(0)
    if go_t.ndim == 2:
        go_t = go_t.view(1, 1, 3, 3)
    if bp_t.ndim == 3:
        bp_t = bp_t.unsqueeze(0)
    if bp_t.ndim == 4 and bp_t.shape[0] != 1:
        bp_t = bp_t.unsqueeze(0)

    with torch.no_grad():
        smpl_out = model.smpl(
            betas=betas_t,
            global_orient=go_t,
            body_pose=bp_t,
            pose2rot=False,
        )
    verts = smpl_out.vertices[0].detach().cpu().numpy().astype(np.float64)
    joints = smpl_out.joints[0].detach().cpu().numpy().astype(np.float64)
    faces = np.asarray(model.smpl.faces, dtype=np.int64)
    return {
        "vertices": verts,
        "joints3d": _smpl_joints_to_cocoplus(joints),
        "joints3d_smpl": joints,
        "betas": np.asarray(betas).reshape(-1)[:10].astype(np.float64),
        "global_orient": go,
        "body_pose": bp,
        "faces": faces,
    }