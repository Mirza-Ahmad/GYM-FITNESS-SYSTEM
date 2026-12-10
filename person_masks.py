"""Person segmentation masks for HMR2 multi-view silhouette fitting.
Uses Ultralytics YOLOv8-seg (same stack as YOLO boxes in hmr2_backend).
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import numpy as np
_YOLO_SEG = None
def _get_yolo_seg():
    global _YOLO_SEG
    from ultralytics import YOLO
    if _YOLO_SEG is None:
        _YOLO_SEG = YOLO("yolov8n-seg.pt")
    return _YOLO_SEG

def mask_person(img_bgr, conf=0.5):
    """Largest-person binary mask (H, W) uint8 in {0, 1}.
    Falls back to a filled YOLO box if segmentation is empty.
    """
    if img_bgr is None or not hasattr(img_bgr, "shape"):
     raise ValueError("img_bgr must be an OpenCV BGR ndarray")
    h, w = img_bgr.shape[:2]
    model = _get_yolo_seg()
    results = model.predict(source=img_bgr, verbose=False, conf=conf, classes=[0])
    if not results:
        return np.zeros((h, w), dtype=np.uint8)
    r0 = results[0]
    # Prefer instance masks
    if r0.masks is not None and len(r0.masks.data) > 0 and r0.boxes is not None and len(r0.boxes) > 0:
        xyxy = r0.boxes.xyxy.detach().cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        idx = int(np.argmax(areas))
        m = r0.masks.data[idx].detach().cpu().numpy()
        # masks.data is often model-input size; resize to original
        if m.shape[0] != h or m.shape[1] != w:
            import cv2
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return (m > 0.5).astype(np.uint8)
    # Fallback: filled detection box
    if r0.boxes is not None and len(r0.boxes) > 0:
        xyxy = r0.boxes.xyxy.detach().cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        idx = int(np.argmax(areas))
        x1, y1, x2, y2 = xyxy[idx].astype(np.int32)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        out = np.zeros((h, w), dtype=np.uint8)
        out[y1 : y2 + 1, x1 : x2 + 1] = 1
        print("[warn] person_masks: no seg mask; using filled YOLO box")
        return out
    print("[warn] person_masks: no person detected; empty mask")
    return np.zeros((h, w), dtype=np.uint8)

def mask_coverage(mask):
    """Fraction of pixels that are person (0..1)."""
    m = np.asarray(mask)
    if m.size == 0:
        return 0.0
    return float(m.astype(np.float64).mean())