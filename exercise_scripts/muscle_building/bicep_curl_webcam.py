"""
bicep_curl_webcam.py
Live webcam bicep curl form checker.
Behaviour
---------
* Opens the system default camera (index 0), or pass a camera index as the
  first CLI argument, e.g.  python bicep_curl_webcam.py 1
* Uses MediaPipe PoseLandmarker in LIVE_STREAM mode (async, low latency).
* Mirrors the frame so the user sees a natural reflection.
POSITION GATE
-------------
No skeleton or analysis panels are drawn until the user is standing correctly
for the detected view:
    Side view  - at least ONE side (left OR right) must have shoulder,
                 elbow, and hip all visible (visibility > 0.5).
    Front view - BOTH sides must have shoulder, elbow, and hip visible.
While the gate is failing the screen shows:
  - A semi-transparent darkened overlay.
  - The currently detected view label.
  - Instructions on how to fix the position.
  - A list of the specific body parts that are still missing.
  - A pulsing border to attract attention.
Once the gate passes the full analysis overlay is shown (skeleton, arm/spine
cards, rep counter) using identical logic to the video-file mode.
Usage
-----
    python bicep_curl_webcam.py          # camera 0
    python bicep_curl_webcam.py 1        # camera 1
Press Q or ESC to quit.  Session stats are printed on exit.
"""
import sys
import math
import os
import time
import threading
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
# ---------------------------------------------------------------------------
# Path setup  (mirrors bicep_curl.py)
# ---------------------------------------------------------------------------
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_ROOT = os.path.dirname(_THIS_DIR)
MODELS_DIR   = os.path.join(_SCRIPTS_ROOT, "models")
MODEL_FILE   = os.path.join(MODELS_DIR, "pose_landmarker_full.task")
os.makedirs(MODELS_DIR, exist_ok=True)
# ---------------------------------------------------------------------------
# Thresholds / constants  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
ARM_DOWN_ANGLE = 160
ARM_UP_ANGLE   = 30
SPINE_MAX_LEAN = 12
ELBOW_CENTER_RATIO  = 0.12
ELBOW_MINOR_RATIO   = 0.25
FRONT_FLARE_GOOD_RATIO  = 0.15
FRONT_FLARE_MINOR_RATIO = 0.20
SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO  = 0.16
FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO = 0.22
FRONT_DEPTH_MAX_Z_DIFF = 0.12
Z_EPSILON = 0.005
FRONT_FLARE_SMOOTH_WINDOW  = 5
FRONT_FLARE_PERSIST_FRAMES = 3
FRONT_FLARE_BASELINE_ALPHA = 0.15
SIDE_ARM_VISIBILITY_LOCK_DELTA = 0.08
SIDE_ARM_DEPTH_LOCK_DELTA      = 0.04
SIDE_ARM_SWITCH_DROP_FRAMES    = 8
SIDE_ARM_LOCK_AFTER            = 5
SIDE_ARM_VISIBILITY_WEIGHT     = 0.75
SIDE_ARM_DEPTH_WEIGHT          = 0.25
# MediaPipe landmark indices
NOSE           = 0
LEFT_SHOULDER  = 11;  RIGHT_SHOULDER = 12
LEFT_ELBOW     = 13;  RIGHT_ELBOW    = 14
LEFT_WRIST     = 15;  RIGHT_WRIST    = 16
LEFT_HIP       = 23;  RIGHT_HIP      = 24
# Colors (BGR)
COLOR_JOINT       = (255, 255, 255)
COLOR_GOOD        = ( 60, 200,  60)
COLOR_INFO        = (220, 220, 220)
COLOR_WARN        = ( 30, 180, 220)
COLOR_BAD         = ( 60,  60, 220)
COLOR_TEXT        = (255, 255, 255)
COLOR_TEXT_SHADOW = (  0,   0,   0)
COLOR_DROP        = (220, 220, 220)
LEVEL_GOOD    = "GOOD"
LEVEL_INFO    = "INFO"
LEVEL_WARNING = "WARNING"
LEVEL_ERROR   = "ERROR"
REP_DOWN_ANGLE = 150
REP_UP_ANGLE   = 60
# Visibility threshold for the position gate check
GATE_VISIBILITY_THRESH = 0.50
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)
INDEX_MAP = {
    "nose":           NOSE,
    "left_shoulder":  LEFT_SHOULDER,
    "left_elbow":     LEFT_ELBOW,
    "left_wrist":     LEFT_WRIST,
    "left_hip":       LEFT_HIP,
    "right_shoulder": RIGHT_SHOULDER,
    "right_elbow":    RIGHT_ELBOW,
    "right_wrist":    RIGHT_WRIST,
    "right_hip":      RIGHT_HIP,
}
# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------
def ensure_model_downloaded():
    if not os.path.exists(MODEL_FILE):
        print(f"Downloading pose model to {MODEL_FILE} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Download complete.")
    return MODEL_FILE
# ---------------------------------------------------------------------------
# Geometry helpers  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
def xy(p):
    return p[0], p[1]

def midpoint(a, b):
    return ((a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2)

def angle_between_three_points(a, b, c):
    ax, ay = xy(a); bx, by = xy(b); cx, cy = xy(c)
    v1 = (ax-bx, ay-by); v2 = (cx-bx, cy-by)
    dot  = v1[0]*v2[0] + v1[1]*v2[1]
    denom = math.hypot(*v1) * math.hypot(*v2) + 1e-9
    return math.degrees(math.acos(max(-1.0, min(1.0, dot/denom))))

def spine_lean_angle(hip, shoulder):
    hx, hy = xy(hip); sx, sy = xy(shoulder)
    torso = (sx-hx, sy-hy)
    dot = torso[1] * (-1.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot/(math.hypot(*torso)+1e-9)))))

def signed_elbow_position(elbow, shoulder, hip):
    ex, ey = xy(elbow); sx, sy = xy(shoulder); hx, hy = xy(hip)
    tdx, tdy = hx-sx, hy-sy
    tl = math.hypot(tdx, tdy)
    if tl < 1e-9:
        return 0.0
    return (tdx*(ey-sy) - tdy*(ex-sx)) / (tl*tl)

def classify_spine(spine_angle):
    if spine_angle <= SPINE_MAX_LEAN:
        return LEVEL_GOOD, "STRAIGHT", COLOR_GOOD, f"Spine straight ({spine_angle:.1f} deg)"
    return LEVEL_ERROR, "LEANING", COLOR_BAD, f"Spine leaning {spine_angle:.1f} deg"

def classify_drift_magnitude(abs_ratio):
    if abs_ratio <= ELBOW_CENTER_RATIO: return "centered"
    if abs_ratio <= ELBOW_MINOR_RATIO:  return "minor"
    return "major"

def determine_side_facing(points, side):
    nose     = points.get("nose")
    shoulder = points.get(f"{side}_shoulder")
    if nose is None or shoulder is None:
        return "unknown"
    return "right" if nose[0] > shoulder[0] else "left"

def classify_drift_direction(signed_ratio, facing):
    if facing == "right": return "forward" if signed_ratio < 0 else "backward"
    if facing == "left":  return "forward" if signed_ratio > 0 else "backward"
    return "forward" if signed_ratio < 0 else "backward"

def classify_side_elbow(signed_ratio, elbow_angle, elbow, shoulder, hip, side_facing):
    abs_ratio = abs(signed_ratio)
    magnitude = classify_drift_magnitude(abs_ratio)
    direction = classify_drift_direction(signed_ratio, side_facing)
    depth_off = elbow[2] - (shoulder[2]+hip[2])/2.0
    is_down   = elbow_angle >= ARM_DOWN_ANGLE
    is_up     = elbow_angle <= ARM_UP_ANGLE
    phase     = "DOWN" if is_down else ("UP" if is_up else "MID")
    if magnitude == "centered":
        if is_down:
            return LEVEL_INFO, "NEAR RIBCAGE", COLOR_INFO, "Arm down, elbow centered", depth_off
        return LEVEL_GOOD, "NEAR RIBCAGE", COLOR_GOOD, "Elbow tight to ribcage", depth_off
    if magnitude == "minor":
        status = "DRIFT FORWARD" if direction == "forward" else "DRIFT BACKWARD"
        return LEVEL_WARNING, status, COLOR_WARN, f"Elbow drifting {direction}", depth_off
    status = "TOO FAR FORWARD" if direction == "forward" else "TOO FAR BACKWARD"
    return LEVEL_ERROR, status, COLOR_BAD, f"Elbow {direction} too far ({phase})", depth_off
# ---------------------------------------------------------------------------
# FrontElbowFlareStabilizer  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
class FrontElbowFlareStabilizer:
    def __init__(self):
        self.history       = {"left": [], "right": []}
        self.baseline      = {"left": None, "right": None}
        self.pending_level = {"left": None, "right": None}
        self.pending_count = {"left": 0,    "right": 0}
        self.stable_level  = {"left": LEVEL_GOOD, "right": LEVEL_GOOD}

    def _smoothed_ratio(self, side, raw):
        h = self.history[side]
        h.append(raw)
        if len(h) > FRONT_FLARE_SMOOTH_WINDOW: h.pop(0)
        return sum(h)/len(h)

    def _update_baseline(self, side, sm, is_down):
        if self.baseline[side] is None:
            # Initialize from the very first frame we see this side, regardless
            # of arm position. This ensures baseline is ready before the first
            # curl, preventing false-positive flare errors on the opening reps.
            self.baseline[side] = sm
        elif is_down:
            # Once established, refine the baseline only at the resting position.
            a = FRONT_FLARE_BASELINE_ALPHA
            self.baseline[side] = (1-a)*self.baseline[side] + a*sm

    def adjusted_ratio(self, side, raw, is_down):
        sm = self._smoothed_ratio(side, raw)
        self._update_baseline(side, sm, is_down)
        bl = self.baseline[side] if self.baseline[side] is not None else 0.0
        return max(0.0, sm-bl)

    def stabilize_level(self, side, raw_level):
        cur = self.stable_level[side]
        if raw_level == cur:
            self.pending_level[side] = None; self.pending_count[side] = 0
            return cur
        if level_rank(raw_level) < level_rank(cur):
            self.stable_level[side] = raw_level
            self.pending_level[side] = None; self.pending_count[side] = 0
            return raw_level
        if self.pending_level[side] == raw_level:
            self.pending_count[side] += 1
        else:
            self.pending_level[side] = raw_level; self.pending_count[side] = 1
        if self.pending_count[side] >= FRONT_FLARE_PERSIST_FRAMES:
            self.stable_level[side] = raw_level
            self.pending_level[side] = None; self.pending_count[side] = 0
            return raw_level
        return cur


def classify_front_elbow_flare(elbow, shoulder, shoulder_width, torso_center_x,
                                stabilizer=None, side=None, elbow_angle=None):
    if shoulder_width < 1e-9:
        return LEVEL_ERROR, "UNKNOWN", COLOR_BAD, "Could not validate elbow flare", 0.0
    sh_from_ctr = abs(shoulder[0] - torso_center_x)
    el_from_ctr = abs(elbow[0]   - torso_center_x)
    raw_ratio   = max(0.0, el_from_ctr - sh_from_ctr) / shoulder_width
    flare_ratio = raw_ratio
    if stabilizer is not None and side in ("left", "right"):
        is_down = (elbow_angle is not None) and (elbow_angle >= ARM_DOWN_ANGLE)
        flare_ratio = stabilizer.adjusted_ratio(side, raw_ratio, is_down)
    if flare_ratio <= FRONT_FLARE_GOOD_RATIO:
        rl, st, co, ti = LEVEL_GOOD,    "ELBOW CLOSE",  COLOR_GOOD, "Elbow close to torso"
    elif flare_ratio <= FRONT_FLARE_MINOR_RATIO:
        rl, st, co, ti = LEVEL_WARNING, "SLIGHT FLARE", COLOR_WARN, "Keep elbow closer to torso"
    else:
        rl, st, co, ti = LEVEL_ERROR,   "ELBOW FLARED", COLOR_BAD,  "Keep elbow close to torso"
    if stabilizer is not None and side in ("left", "right"):
        fl = stabilizer.stabilize_level(side, rl)
        if fl != rl:
            if fl == LEVEL_GOOD:    st, co, ti = "ELBOW CLOSE",  COLOR_GOOD, "Elbow close to torso"
            elif fl == LEVEL_WARNING: st, co, ti = "SLIGHT FLARE", COLOR_WARN, "Keep elbow closer to torso"
            else:                     st, co, ti = "ELBOW FLARED", COLOR_BAD,  "Keep elbow close to torso"
        return fl, st, co, ti, flare_ratio
    return rl, st, co, ti, flare_ratio
# ---------------------------------------------------------------------------
# View detection  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
def detect_view(points):
    required = ["left_shoulder","right_shoulder","left_hip","right_hip"]
    if not all(k in points for k in required):
        return "unknown", 0.0
    ls = points["left_shoulder"];  rs = points["right_shoulder"]
    lh = points["left_hip"];       rh = points["right_hip"]
    sw  = abs(ls[0]-rs[0]);  hw  = abs(lh[0]-rh[0])
    sc  = midpoint(ls, rs);  hc  = midpoint(lh, rh)
    th  = abs(sc[1]-hc[1])
    wr  = sw/(th+1e-9);      hwr = hw/(sw+1e-9)
    sdz = abs(ls[2]-rs[2]);  hdz = abs(lh[2]-rh[2])
    avgz = (sdz+hdz)/2.0
    nose = points.get("nose")
    nose_off = 0.0
    if nose is not None:
        mnx = min(ls[0],rs[0]); mxx = max(ls[0],rs[0])
        if   nose[0] < mnx: nose_off = mnx - nose[0]
        elif nose[0] > mxx: nose_off = nose[0] - mxx
    nose_ratio  = nose_off/(sw+1e-9)
    side_head   = nose_ratio > 0.18
    side_depth  = avgz >= FRONT_DEPTH_MAX_Z_DIFF
    strong_side  = (side_head or wr <= SIDE_VIEW_MAX_SHOULDER_WIDTH_RATIO
                    or hwr <= 0.25 or side_depth)
    strong_front = (wr >= FRONT_VIEW_MIN_SHOULDER_WIDTH_RATIO and hwr >= 0.35
                    and not side_head and not side_depth)
    if strong_side:  return "side",  wr
    if strong_front: return "front", wr
    return "three_quarter", wr
# ---------------------------------------------------------------------------
# Landmark extraction
# ---------------------------------------------------------------------------
def extract_points(landmarks_list, width, height, vis_thresh=0.45):
    points = {}
    for name, idx in INDEX_MAP.items():
        lm = landmarks_list[idx]
        if lm.visibility >= vis_thresh:
            points[name] = (lm.x*width, lm.y*height, lm.z, lm.visibility)
    return points
# ---------------------------------------------------------------------------
# POSITION GATE  (new for webcam mode)
# ---------------------------------------------------------------------------
def check_position_gate(points, detected_view):
    """
    Returns (gate_ok: bool, missing_parts: list[str])
    Side view  -> at least ONE side must have shoulder + elbow + hip visible.
    Front view -> BOTH sides must have shoulder + elbow + hip visible.
    unknown / three_quarter -> gate always fails.
    """
    if detected_view not in ("side", "front"):
        return False, ["Stand in SIDE or FRONT view of the camera"]

    def side_ok(side):
        needed  = [f"{side}_shoulder", f"{side}_elbow", f"{side}_hip"]
        missing = [n.replace(f"{side}_", "").upper() for n in needed if n not in points]
        return len(missing) == 0, missing

    if detected_view == "side":
        ok_l, miss_l = side_ok("left")
        ok_r, miss_r = side_ok("right")
        if ok_l or ok_r:
            return True, []
        # Report whichever side has fewer missing parts
        if len(miss_l) <= len(miss_r):
            return False, [f"Left {p}" for p in miss_l]
        return False, [f"Right {p}" for p in miss_r]
    # front
    ok_l, miss_l = side_ok("left")
    ok_r, miss_r = side_ok("right")
    missing = [f"Left {p}" for p in miss_l] + [f"Right {p}" for p in miss_r]
    return (ok_l and ok_r), missing
# ---------------------------------------------------------------------------
# Analysis checks  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
def check_side_view(points, side):
    needed = [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hip"]
    if not all(k in points for k in needed):
        return None
    shoulder = points[f"{side}_shoulder"]
    elbow    = points[f"{side}_elbow"]
    wrist    = points[f"{side}_wrist"]
    hip      = points[f"{side}_hip"]
    ea  = angle_between_three_points(shoulder, elbow, wrist)
    sa  = spine_lean_angle(hip, shoulder)
    sr  = signed_elbow_position(elbow, shoulder, hip)
    tl  = math.hypot(shoulder[0]-hip[0], shoulder[1]-hip[1])
    sf  = determine_side_facing(points, side)
    el, es, ec, et, edo = classify_side_elbow(sr, ea, elbow, shoulder, hip, sf)
    sl, ss, sc, st      = classify_spine(sa)
    return dict(view="side", side=side,
                shoulder=shoulder, elbow=elbow, wrist=wrist, hip=hip,
                elbow_angle=ea, spine_angle=sa, torso_length=tl,
                signed_ratio=sr, side_facing=sf, elbow_depth_offset=edo,
                elbow_level=el, elbow_status=es, elbow_color=ec, elbow_tip=et,
                spine_level=sl, spine_status=ss, spine_color=sc, spine_tip=st,
                is_down=ea>=ARM_DOWN_ANGLE, is_up=ea<=ARM_UP_ANGLE)


def check_front_view(points, side, stabilizer=None):
    required = ["left_shoulder","right_shoulder","left_hip","right_hip",
                f"{side}_shoulder",f"{side}_elbow",f"{side}_wrist",f"{side}_hip"]
    if not all(k in points for k in required):
        return None
    shoulder = points[f"{side}_shoulder"]; elbow = points[f"{side}_elbow"]
    wrist    = points[f"{side}_wrist"];    hip   = points[f"{side}_hip"]
    ls = points["left_shoulder"]; rs = points["right_shoulder"]
    lh = points["left_hip"];      rh = points["right_hip"]
    sc  = midpoint(ls, rs);  hc = midpoint(lh, rh)
    sw  = abs(ls[0]-rs[0])
    ea  = angle_between_three_points(shoulder, elbow, wrist)
    sa  = spine_lean_angle(hc, sc)
    tcx = sc[0]
    el, es, ec, et, fr = classify_front_elbow_flare(
        elbow, shoulder, sw, tcx,
        stabilizer=stabilizer, side=side, elbow_angle=ea)
    sl, ss, sc2, st = classify_spine(sa)
    return dict(view="front", side=side,
                shoulder=shoulder, elbow=elbow, wrist=wrist, hip=hip,
                elbow_angle=ea, spine_angle=sa, shoulder_width=sw, flare_ratio=fr,
                elbow_level=el, elbow_status=es, elbow_color=ec, elbow_tip=et,
                spine_level=sl, spine_status=ss, spine_color=sc2, spine_tip=st,
                is_down=ea>=ARM_DOWN_ANGLE, is_up=ea<=ARM_UP_ANGLE)
# ---------------------------------------------------------------------------
# Side-arm tracker helpers  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
def landmark_visibility(points, name):
    p = points.get(name) if points else None
    if p is None: return 0.0
    return float(p[3]) if len(p) >= 4 else 1.0

def side_visibility_score(points, side):
    names = [f"{side}_shoulder",f"{side}_elbow",f"{side}_wrist",f"{side}_hip"]
    return sum(landmark_visibility(points,n) for n in names)/len(names)

def side_average_z(points, side):
    names = [f"{side}_shoulder",f"{side}_elbow",f"{side}_wrist",f"{side}_hip"]
    zs = [points[n][2] for n in names if points and points.get(n) is not None]
    return sum(zs)/len(zs) if zs else None

def side_landmark_count(points, side):
    names = [f"{side}_shoulder",f"{side}_elbow",f"{side}_wrist",f"{side}_hip"]
    return sum(1 for n in names if points and points.get(n) is not None)

def side_selection_signal(points):
    if not points:
        return None, {}
    lv = side_visibility_score(points,"left");  rv = side_visibility_score(points,"right")
    lz = side_average_z(points,"left");         rz = side_average_z(points,"right")
    vd = lv - rv
    vw = None
    if abs(vd) >= SIDE_ARM_VISIBILITY_LOCK_DELTA:
        vw = "left" if vd > 0 else "right"
    dw = None
    if lz is not None and rz is not None and abs(lz-rz) >= SIDE_ARM_DEPTH_LOCK_DELTA:
        dw = "left" if lz < rz else "right"
    sl_s = SIDE_ARM_VISIBILITY_WEIGHT*lv; sr_s = SIDE_ARM_VISIBILITY_WEIGHT*rv
    if dw == "left":  sl_s += SIDE_ARM_DEPTH_WEIGHT
    elif dw == "right": sr_s += SIDE_ARM_DEPTH_WEIGHT
    lc = side_landmark_count(points,"left"); rc = side_landmark_count(points,"right")
    if lc < 3: sl_s *= 0.25
    if rc < 3: sr_s *= 0.25
    sel = None
    if vw and vw == dw: sel = vw
    elif vw: sel = vw
    elif dw: sel = dw
    elif sl_s > sr_s: sel = "left"
    elif sr_s > sl_s: sel = "right"
    debug = dict(left_visibility=lv, right_visibility=rv, left_z=lz, right_z=rz,
                 visibility_winner=vw, depth_winner=dw, score_left=sl_s, score_right=sr_s)
    return sel, debug

def filter_results_by_primary_side(results, primary_side):
    if primary_side not in ("left","right"): return results
    return [r for r in results if r is not None and r.get("side") == primary_side]


class StableSideArmTracker:
    def __init__(self):
        self.locked_side          = None
        self.candidate_side       = None
        self.candidate_count      = 0
        self.low_confidence_count = 0

    def update(self, points):
        candidate, debug = side_selection_signal(points)
        if candidate not in ("left","right"):
            return self.locked_side
        if self.locked_side is None:
            if candidate == self.candidate_side: self.candidate_count += 1
            else: self.candidate_side = candidate; self.candidate_count = 1
            if self.candidate_count >= SIDE_ARM_LOCK_AFTER: self.locked_side = candidate
            return self.locked_side or candidate
        other = "right" if self.locked_side == "left" else "left"
        lv = debug.get(f"{self.locked_side}_visibility", 0.0)
        ov = debug.get(f"{other}_visibility", 0.0)
        if candidate != self.locked_side and ov > lv + SIDE_ARM_VISIBILITY_LOCK_DELTA:
            self.low_confidence_count += 1
        else:
            self.low_confidence_count = 0
        if self.low_confidence_count >= SIDE_ARM_SWITCH_DROP_FRAMES:
            self.locked_side = candidate
            self.candidate_side = candidate
            self.candidate_count = SIDE_ARM_LOCK_AFTER
            self.low_confidence_count = 0
        return self.locked_side
# ---------------------------------------------------------------------------
# UI helpers  (identical to bicep_curl.py)
# ---------------------------------------------------------------------------
def level_rank(level):
    return {LEVEL_ERROR:3, LEVEL_WARNING:2, LEVEL_INFO:1}.get(level, 0)

def level_color(level):
    return {LEVEL_ERROR:COLOR_BAD, LEVEL_WARNING:COLOR_WARN, LEVEL_INFO:COLOR_INFO}.get(level, COLOR_GOOD)

def level_text(level):
    return {LEVEL_ERROR:"ERROR", LEVEL_WARNING:"WARNING", LEVEL_INFO:"INFO"}.get(level, "GOOD")

def combined_level(*levels):
    return max(levels, key=level_rank)

def fit_text_to_width(text, max_width, scale, thick):
    if not text or max_width <= 0: return str(text or "")
    t = str(text)
    if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
        return t
    clipped = t
    while len(clipped) > 4:
        clipped = clipped[:-4]+"..."
        if cv2.getTextSize(clipped, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
            return clipped
        clipped = clipped[:-3]
    return "..."

def wrap_text_to_width(text, max_width, scale, thick):
    if not text: return []
    text = str(text).strip()
    if max_width <= 0: return [text]
    words = text.split(); lines = []; cur = ""
    for word in words:
        cand = word if not cur else cur+" "+word
        if cv2.getTextSize(cand, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= max_width:
            cur = cand
        else:
            if cur: lines.append(cur)
            if cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > max_width:
                lines.append(fit_text_to_width(word, max_width, scale, thick)); cur=""
            else:
                cur = word
    if cur: lines.append(cur)
    return lines

def _text_width(text, scale, thick):
    return cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]

def put_text(image, text, org, scale, color, thick=2):
    x, y = int(org[0]), int(org[1]); text = str(text)
    cv2.putText(image,text,(x+1,y+1),cv2.FONT_HERSHEY_SIMPLEX,scale,COLOR_TEXT_SHADOW,thick+1,cv2.LINE_AA)
    cv2.putText(image,text,(x,y),    cv2.FONT_HERSHEY_SIMPLEX,scale,color,            thick,  cv2.LINE_AA)

def blend_box(image, x, y, w, h, alpha=0.65, border=True):
    ih,iw = image.shape[:2]
    x=int(max(0,min(x,iw-1))); y=int(max(0,min(y,ih-1)))
    w=int(max(1,min(w,iw-x))); h=int(max(1,min(h,ih-y)))
    ov=image.copy()
    cv2.rectangle(ov,(x,y),(x+w,y+h),(15,15,15),-1,cv2.LINE_AA)
    cv2.addWeighted(ov,alpha,image,1-alpha,0,image)
    if border:
        cv2.rectangle(image,(x,y),(x+w,y+h),(95,95,95),1,cv2.LINE_AA)

def draw_title_pill(image, title, anchor="top_left"):
    ih,iw = image.shape[:2]; S=max(ih,iw)/1100.0
    sc=max(0.70,0.95*S); tk=max(2,int(3*S)); px=int(22*S); py=int(17*S)
    (tw,th),_ = cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,sc,tk)
    w=tw+px*2; h=th+py*2
    x=15 if anchor=="top_left" else iw-w-15; y=15
    blend_box(image,x,y,w,h,alpha=0.72)
    put_text(image,title,(x+px,y+py+th),sc,COLOR_TEXT,tk)

def draw_status_header(image, x, y, title, level, scale, thick, dot_r):
    color=level_color(level)
    put_text(image,title,(x,y),scale,COLOR_TEXT,thick)
    cv2.circle(image,(x+dot_r,y+int(34*scale)),dot_r,color,-1,cv2.LINE_AA)
    put_text(image,level_text(level),(x+dot_r*3,y+int(40*scale)),scale,color,thick)

def draw_panel(image, title, level, lines, anchor="top_left", y_offset=80, width=None):
    ih,iw = image.shape[:2]; S=max(ih,iw)/1100.0
    tsc=max(0.45,0.62*S); bsc=max(0.34,0.46*S); ssc=max(0.30,0.38*S)
    tk=max(1,int(2*S)); pad=max(10,int(18*S)); lh=max(23,int(30*S))
    dot_r=max(6,int(8*S)); bbh=max(70,int(95*S))
    clean=[]
    for ln in lines:
        if isinstance(ln,(list,tuple)): clean.append(" ".join(map(str,ln)))
        elif ln is not None: clean.append(str(ln))
    if width is None:
        mw=max(_text_width(title,tsc,tk), _text_width(level_text(level),tsc,tk)+dot_r*3)
        for ln in clean: mw=max(mw,_text_width(ln,bsc,tk))
        w=mw+pad*2
    else:
        w=int(width)
    w=max(w,int(iw*0.24)); w=min(w,iw-10); mtw=max(10,w-pad*2)
    wl=[]
    for ln in clean:
        sc2=ssc if ln.startswith("(") else bsc
        for part in wrap_text_to_width(ln,mtw,sc2,tk): wl.append((part,sc2))
    hdr_h=lh*2; h=pad*2+hdr_h+lh*len(wl)
    if   anchor=="top_right":     x=iw-w-18; y=y_offset
    elif anchor=="bottom_left":   x=18;      y=ih-bbh-h-18
    elif anchor=="bottom_center": x=iw//2-w//2; y=ih-bbh-h-18
    elif anchor=="bottom_right":  x=iw-w-18; y=ih-bbh-h-18
    else:                         x=18;      y=y_offset
    if anchor=="bottom_center": y=max(int(ih*0.58),y)
    x=max(5,min(x,iw-w-5)); y=max(5,min(y,ih-bbh-h-5))
    blend_box(image,x,y,w,h,alpha=0.67)
    tx=x+pad; ty=y+pad+int(18*S)
    draw_status_header(image,tx,ty,title,level,tsc,tk,dot_r)
    by=y+pad+hdr_h+int(10*S)
    for i,(ln,sc2) in enumerate(wl):
        put_text(image,ln,(tx,by+i*lh),sc2,COLOR_TEXT,tk)

def draw_bottom_legend(image, tip):
    ih,iw = image.shape[:2]; S=max(ih,iw)/1100.0
    bar_h=max(70,int(95*S)); y=ih-bar_h
    ov=image.copy(); cv2.rectangle(ov,(0,y),(iw,ih),(12,12,12),-1)
    cv2.addWeighted(ov,0.80,image,0.20,0,image)
    sc=max(0.38,0.50*S); tk=max(1,int(2*S))
    ly=y+int(bar_h*0.42); ty2=y+int(bar_h*0.78)
    x=int(70*S)
    for color,label in [(COLOR_GOOD,"GOOD"),(COLOR_WARN,"WARNING"),(COLOR_BAD,"ERROR")]:
        cv2.circle(image,(x,ly-int(7*S)),max(7,int(9*S)),color,-1,cv2.LINE_AA)
        put_text(image,label,(x+int(28*S),ly),sc,COLOR_TEXT,tk)
        x+=int(185*S)
    pfx="TIP:"; tip_x=int(70*S)
    put_text(image,pfx,(tip_x,ty2),sc,COLOR_GOOD,tk)
    pw=_text_width(pfx,sc,tk); tx2=tip_x+pw+int(18*S)
    mw=iw-tx2-int(25*S)
    put_text(image,fit_text_to_width(tip,mw,sc,tk),(tx2,ty2),sc,COLOR_TEXT,tk)

def draw_pose_only(image, result, joint_color_override=None):
    if result is None: return
    ih,iw = image.shape[:2]; S=max(ih,iw)/800.0
    lt=max(3,int(5*S)); tt=max(2,int(3*S)); dt=max(1,int(2*S))
    jr=max(7,int(10*S)); er=max(10,int(15*S)); ol=max(2,int(3*S))
    sh=tuple(map(int,xy(result["shoulder"]))); el=tuple(map(int,xy(result["elbow"])))
    wr=tuple(map(int,xy(result["wrist"])));    hp=tuple(map(int,xy(result["hip"])))
    # Use override color for bone lines if provided
    bone_col = joint_color_override if joint_color_override else (255,190,80)
    spine_col = joint_color_override if joint_color_override else (255,255,255)
    cv2.line(image,sh,hp,spine_col,tt,cv2.LINE_AA)
    cv2.line(image,sh,el,bone_col,lt,cv2.LINE_AA)
    cv2.line(image,el,wr,bone_col,lt,cv2.LINE_AA)
    if result["view"]=="side":
        sx,sy=xy(result["shoulder"]); hx,hy=xy(result["hip"]); ex,ey=xy(result["elbow"])
        dx,dy=hx-sx,hy-sy; l2=dx**2+dy**2
        if l2>1e-9:
            t=((ex-sx)*dx+(ey-sy)*dy)/l2
            foot=(int(sx+t*dx),int(sy+t*dy))
            cv2.line(image,el,foot,COLOR_DROP,dt,cv2.LINE_AA)
    jc = joint_color_override if joint_color_override else COLOR_JOINT
    for pt in (sh,wr,hp):
        cv2.circle(image,pt,jr,jc,-1,cv2.LINE_AA)
        cv2.circle(image,pt,jr,(20,20,20),ol,cv2.LINE_AA)
    elbow_col = joint_color_override if joint_color_override else result["elbow_color"]
    cv2.circle(image,el,er,elbow_col,-1,cv2.LINE_AA)
    cv2.circle(image,el,er,(20,20,20),ol,cv2.LINE_AA)

def draw_front_torso_guide(image, points):
    needed=["left_shoulder","right_shoulder","left_hip","right_hip"]
    if not all(k in points for k in needed): return
    ls=tuple(map(int,xy(points["left_shoulder"]))); rs=tuple(map(int,xy(points["right_shoulder"])))
    lh=tuple(map(int,xy(points["left_hip"])));      rh=tuple(map(int,xy(points["right_hip"])))
    g=(245,245,245)
    cv2.line(image,ls,rs,g,2,cv2.LINE_AA); cv2.line(image,rs,rh,g,2,cv2.LINE_AA)
    cv2.line(image,rh,lh,g,2,cv2.LINE_AA); cv2.line(image,lh,ls,g,2,cv2.LINE_AA)

def result_by_side(results, side):
    for r in results:
        if r is not None and r.get("side")==side: return r
    return None

def position_text(result):
    return "UP" if result["is_up"] else "DOWN" if result["is_down"] else "MID-REP"

def side_elbow_correction_tip(result):
    status=result.get("elbow_status",""); level=result.get("elbow_level",LEVEL_GOOD)
    if level not in (LEVEL_WARNING,LEVEL_ERROR): return "Elbow close to torso"
    if "BACKWARD" in status: return "Bring elbow forward and keep it close to torso"
    if "FORWARD"  in status: return "Move elbow backward and keep it close to torso"
    return result.get("elbow_tip","Keep elbow close to torso")

def arm_detail_lines(result):
    tip = side_elbow_correction_tip(result) if result.get("view")=="side" else result["elbow_tip"]
    lines = [
        f"Arm   : {result['elbow_angle']:.1f} deg -> {position_text(result)}",
        f"Back  : {result['spine_angle']:.1f} deg -> {result['spine_status']}",
        f"Elbow : {result['elbow_status']} [{result['elbow_level']}]",
        f"Tip   : {tip}",
    ]
    if result.get("view")=="front":
        lines.append(f"(flare: {result['flare_ratio']:.2f} | sw: {result['shoulder_width']:.0f}px)")
    else:
        lines.append(f"(signed: {result['signed_ratio']:+.2f} | torso: {result['torso_length']:.0f}px)")
    return lines

def front_error_lines(left, right):
    errors=[]
    for label,r in [("LEFT",left),("RIGHT",right)]:
        if not r: continue
        if r["spine_level"] in (LEVEL_WARNING,LEVEL_ERROR): errors.append(f"{label}: {r['spine_tip']}")
        if r["elbow_level"] in (LEVEL_WARNING,LEVEL_ERROR): errors.append(f"{label}: {r['elbow_tip']}")
    return errors

def draw_side_interface(image, results):
    """Draws only the view title pill. Panels removed — status bar handles all feedback."""
    draw_title_pill(image, "SIDE VIEW", "top_left")

def draw_front_interface(image, results, points):
    """Draws view title pill and torso outline. Panels removed — status bar handles feedback."""
    draw_title_pill(image, "FRONT VIEW", "top_left")
    draw_front_torso_guide(image, points)


# ---------------------------------------------------------------------------
# Position-gate overlay  (NEW for webcam mode)
# ---------------------------------------------------------------------------

def draw_position_gate_overlay(image, detected_view, missing_parts):
    """
    Full-frame overlay shown when the user is not positioned correctly.
    No skeleton or analysis panels are drawn — only guidance text.
    """
    ih, iw = image.shape[:2]
    S  = max(ih, iw) / 900.0
    sc = max(0.50, 0.65 * S)
    tk = max(1, int(2 * S))
    lh = int(38 * S)
    # Darken the frame slightly so text is readable
    ov = image.copy()
    cv2.rectangle(ov, (0,0), (iw,ih), (0,0,0), -1)
    cv2.addWeighted(ov, 0.35, image, 0.65, 0, image)
    # ── View label and instruction ──────────────────────────────────────────
    if detected_view == "side":
        view_label = "SIDE VIEW DETECTED"
        view_inst  = "Show ONE side to camera: shoulder, elbow & hip must be visible."
    elif detected_view == "front":
        view_label = "FRONT VIEW DETECTED"
        view_inst  = "Face camera: BOTH shoulders, elbows & hips must be visible."
    else:
        view_label = "NO VALID VIEW"
        view_inst  = "Stand SIDEWAYS or FACING the camera fully."

    title = "POSITION YOURSELF CORRECTLY"
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, sc*1.1, tk+1)
    ty = int(ih * 0.18)
    put_text(image, title, (iw//2 - tw//2, ty), sc*1.1, COLOR_WARN, tk+1)

    (vw2, _), _ = cv2.getTextSize(view_label, cv2.FONT_HERSHEY_SIMPLEX, sc, tk)
    put_text(image, view_label, (iw//2 - vw2//2, ty + lh + 4), sc, COLOR_INFO, tk)

    wrapped = wrap_text_to_width(view_inst, int(iw*0.72), sc*0.85, tk)
    for i, line in enumerate(wrapped):
        (lw2, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, sc*0.85, tk)
        put_text(image, line, (iw//2 - lw2//2, ty + lh*(2+i) + 8), sc*0.85, COLOR_TEXT, tk)

    # ── Missing-parts checklist ─────────────────────────────────────────────
    if missing_parts:
        oy = ty + lh*(2 + len(wrapped)) + int(20*S)
        miss_title = "MISSING FROM FRAME:"
        (mtw, _), _ = cv2.getTextSize(miss_title, cv2.FONT_HERSHEY_SIMPLEX, sc*0.85, tk)
        put_text(image, miss_title, (iw//2 - mtw//2, oy), sc*0.85, COLOR_WARN, tk)
        oy += lh
        for part in missing_parts:
            bullet = f"  X  {part}"
            (bw, _), _ = cv2.getTextSize(bullet, cv2.FONT_HERSHEY_SIMPLEX, sc*0.80, tk)
            put_text(image, bullet, (iw//2 - bw//2, oy), sc*0.80, COLOR_BAD, tk)
            oy += int(lh * 0.9)

    # ── Pulsing border ─────────────────────────────────────────────────────
    pulse = int(abs(math.sin(time.time() * 2.5)) * 3) + 1
    cv2.rectangle(image, (pulse,pulse), (iw-pulse,ih-pulse), COLOR_WARN, pulse+1, cv2.LINE_AA)

    # ── Bottom hint ─────────────────────────────────────────────────────────
    hint = "Press Q or ESC to quit"
    sc_h = max(0.35, 0.42*S); tk_h = max(1, int(1.5*S))
    (hw2, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, sc_h, tk_h)
    put_text(image, hint, (iw//2 - hw2//2, ih - int(22*S)), sc_h, COLOR_INFO, tk_h)


# ---------------------------------------------------------------------------
# Rep counter  (identical logic to bicep_curl.py)
# ---------------------------------------------------------------------------

def result_overall_level(view, results):
    active = [r for r in results if r is not None]
    if not active: return LEVEL_ERROR
    levels = []
    for r in active:
        levels.append(r["elbow_level"] if r["elbow_level"]!=LEVEL_INFO else LEVEL_GOOD)
        levels.append(r["spine_level"])
    return combined_level(*(levels or [LEVEL_ERROR]))

def get_rep_angles(view, results):
    active=[r for r in results if r is not None]
    if not active: return []
    if view=="front": return [r["elbow_angle"] for r in active]
    return [active[0]["elbow_angle"]]


class CurlRepCounter:
    # Consecutive bad-form frames required before a rep is marked bad.
    # At 30 fps this equals ~100 ms of sustained bad form, which filters out
    # single-frame MediaPipe jitter that would otherwise ruin good reps.
    BAD_CONFIRM_FRAMES = 3

    def __init__(self):
        self.valid_reps=0; self.bad_reps=0
        self.state="WAITING_SETUP"; self.started=False
        self.last_rep_quality=None; self.rep_had_bad_form=False
        self._consec_bad=0                # consecutive bad-form frame counter
        self.last_rep_detail=""           # human-readable reason for the last rep result
        self._worst_error_this_rep=""     # first confirmed error captured mid-rep
        self.last_rep_time=0.0            # monotonic time of last rep completion
        self._last_view=None              # tracks previous view to detect view changes
        self.message="Stand properly in front or side view, then start with arms down."

    def _is_bad_form(self, view, results):
        return result_overall_level(view, results)==LEVEL_ERROR

    def _track_form(self, bad, results=None):
        """Debounced bad-form tracking.
        Only flags rep_had_bad_form after BAD_CONFIRM_FRAMES consecutive
        bad frames, so a single jitter frame cannot ruin a good rep.
        Captures the error tip from results on first confirmed bad frame."""
        if bad:
            self._consec_bad += 1
            if self._consec_bad >= self.BAD_CONFIRM_FRAMES and not self.rep_had_bad_form:
                self.rep_had_bad_form = True
                # Capture why the form is bad (first occurrence only)
                if results and not self._worst_error_this_rep:
                    for r in results:
                        if r is None: continue
                        if r.get("elbow_level") == LEVEL_ERROR:
                            self._worst_error_this_rep = r.get("elbow_tip", "Elbow out of position")
                            break
                        if r.get("spine_level") == LEVEL_ERROR:
                            self._worst_error_this_rep = r.get("spine_tip", "Spine leaning")
                            break
        else:
            self._consec_bad = 0

    def _reset_rep_state(self):
        self.rep_had_bad_form=False; self._consec_bad=0; self._worst_error_this_rep=""

    def update(self, view, results):
        # ── View-change guard ───────────────────────────────────────────────
        # If the stable view has changed (e.g. user turned from side to front),
        # fully reset all accumulated rep and form state. This prevents bad-form
        # flags built up in side view from contaminating the first front-view rep.
        if self._last_view is not None and self._last_view != view and view in ("front", "side"):
            self.state   = "WAITING_SETUP"
            self.started = False
            self._reset_rep_state()
            self.message = "View changed — lower arms to start position."
        self._last_view = view
        # ── Normal state-machine logic (unchanged) ──────────────────────────
        active=[r for r in results if r is not None]
        if view not in ("front","side") or not active:
            self.state="WAITING_SETUP"; self.started=False
            self._reset_rep_state()
            self.message="Stand properly in front or side view and keep your body visible."
            return
        angles=get_rep_angles(view,results)
        if not angles:
            self.state="WAITING_SETUP"; self.started=False
            self._reset_rep_state()
            self.message="Keep your arm visible in the camera."; return
        is_down=all(a>=REP_DOWN_ANGLE for a in angles)
        is_up  =all(a<=REP_UP_ANGLE   for a in angles)
        bad    =self._is_bad_form(view,results)
        if not self.started:
            if is_down:
                self.started=True; self.state="DOWN_READY"
                self._reset_rep_state()
                self.message="Ready. Curl up to count your first rep."
            else:
                self.state="WAITING_DOWN"
                self._reset_rep_state()
                self.message="Start from the down position before counting reps."
            return
        if self.state=="DOWN_READY":
            any_resting = any(a >= REP_DOWN_ANGLE for a in angles)
            # Only track form during active movement (not while resting at bottom)
            if not is_down and not any_resting:
                self._track_form(bad, results)
            if is_up: self.state="UP_REACHED"; self.message="Lower the dumbbell back down."
            else:     self.message="Curl up."
            return
        if self.state=="UP_REACHED":
            self._track_form(bad, results)
            if is_down:
                if self.rep_had_bad_form:
                    self.bad_reps+=1; self.last_rep_quality="BAD"
                    self.last_rep_detail=self._worst_error_this_rep or "Form error detected"
                    self.message="Bad rep counted. ERROR form detected."
                else:
                    self.valid_reps+=1; self.last_rep_quality="VALID"
                    self.last_rep_detail="Perfect form! Elbow controlled, spine straight."
                    self.message="Rep counted! Good form."
                self._reset_rep_state()
                self.last_rep_time=time.monotonic()
                self.state="DOWN_READY"
            else:
                self.message="Lower the dumbbell back to the down position."


# ===========================================================================
# NEW: Independent single-arm (alternating) rep detection for FRONT VIEW.
#
# Everything in this section is ADDITIVE. CurlRepCounter above is not
# modified in any way, and nothing in this section reads or writes any
# CurlRepCounter attribute. It is a second, independent engine that watches
# the same per-frame `results` list.
#
# Mutual-exclusion guarantee (why this cannot double-count with CurlRepCounter):
#   - CurlRepCounter only counts a rep when BOTH arms travel down -> up -> down
#     TOGETHER (see get_rep_angles() + the all(...) checks in update()).
#   - ArmSingleState (below) only counts a rep for one arm if the OTHER arm
#     stays resting at the down position for the ENTIRE up/down cycle. The
#     instant the "resting" arm leaves rest, the single-arm cycle aborts back
#     to WAITING_DOWN.
#   These two conditions are logical complements: a synchronized two-arm
#   movement always aborts the single-arm state machine (the resting arm
#   moved), and a genuine single-arm movement never satisfies CurlRepCounter's
#   all(...) condition (one arm never left "down"). No motion pattern can
#   satisfy both at once, so no rep can ever be counted by both engines.
# ===========================================================================

class ArmSingleState:
    """
    Per-arm state machine used only for single-arm (alternating) rep
    detection in front view. The bad-form debounce logic is copied verbatim
    from CurlRepCounter so "what counts as bad form" is identical to the
    existing engine — no new form-quality rules are introduced.
    """
    BAD_CONFIRM_FRAMES = CurlRepCounter.BAD_CONFIRM_FRAMES

    def __init__(self, side):
        self.side = side
        self.state = "WAITING_DOWN"      # WAITING_DOWN -> DOWN_READY -> UP_REACHED
        self._consec_bad = 0
        self.rep_had_bad_form = False
        self._worst_error_this_rep = ""
        self.last_rep_quality = None
        self.last_rep_detail = ""
        self.last_rep_time = 0.0
        self.valid_reps = 0
        self.bad_reps = 0

    def _reset_rep_state(self):
        self.rep_had_bad_form = False
        self._consec_bad = 0
        self._worst_error_this_rep = ""

    def _track_form(self, bad, result):
        # Identical debounce behavior to CurlRepCounter._track_form
        if bad:
            self._consec_bad += 1
            if self._consec_bad >= self.BAD_CONFIRM_FRAMES and not self.rep_had_bad_form:
                self.rep_had_bad_form = True
                if result and not self._worst_error_this_rep:
                    if result.get("elbow_level") == LEVEL_ERROR:
                        self._worst_error_this_rep = result.get("elbow_tip", "Elbow out of position")
                    elif result.get("spine_level") == LEVEL_ERROR:
                        self._worst_error_this_rep = result.get("spine_tip", "Spine leaning")
        else:
            self._consec_bad = 0

    def step(self, this_result, other_resting):
        """
        Advance this arm's single-rep state machine by one frame.
        this_result   : the check_front_view(...) dict for THIS arm, or None
                        if occluded this frame.
        other_resting : True if the OTHER arm is currently at/above
                        REP_DOWN_ANGLE (i.e. still resting).
        """
        if this_result is None:
            # Occluded this frame — freeze rather than abort or advance.
            return

        angle = this_result["elbow_angle"]
        bad = (this_result.get("elbow_level") == LEVEL_ERROR or
               this_result.get("spine_level") == LEVEL_ERROR)

        if self.state == "WAITING_DOWN":
            if angle >= REP_DOWN_ANGLE and other_resting:
                self.state = "DOWN_READY"
                self._reset_rep_state()
            return

        if self.state == "DOWN_READY":
            if not other_resting:
                # Other arm started moving too — this is now a synchronized
                # movement, which belongs to CurlRepCounter, not this engine.
                self.state = "WAITING_DOWN"
                self._reset_rep_state()
                return
            self._track_form(bad, this_result)
            if angle <= REP_UP_ANGLE:
                self.state = "UP_REACHED"
            return

        if self.state == "UP_REACHED":
            if not other_resting:
                self.state = "WAITING_DOWN"
                self._reset_rep_state()
                return
            self._track_form(bad, this_result)
            if angle >= REP_DOWN_ANGLE:
                if self.rep_had_bad_form:
                    self.bad_reps += 1
                    self.last_rep_quality = "BAD"
                    self.last_rep_detail = self._worst_error_this_rep or "Form error detected"
                else:
                    self.valid_reps += 1
                    self.last_rep_quality = "VALID"
                    self.last_rep_detail = f"Single-arm ({self.side}) rep — good form."
                self.last_rep_time = time.monotonic()
                self._reset_rep_state()
                self.state = "DOWN_READY"
            return


class SingleArmRepCounter:
    """
    Detects alternating / single-arm curls in FRONT VIEW ONLY, where one arm
    curls while the other stays resting at the down position. Counts these
    as normal valid/bad reps, added on top of CurlRepCounter's synchronized
    two-arm reps (see mutual-exclusion note above the class definitions).
    Runs alongside CurlRepCounter — does not replace or alter it.
    """
    def __init__(self):
        self.left  = ArmSingleState("left")
        self.right = ArmSingleState("right")
        self._last_view = None

    @property
    def valid_reps(self):
        return self.left.valid_reps + self.right.valid_reps

    @property
    def bad_reps(self):
        return self.left.bad_reps + self.right.bad_reps

    @property
    def last_rep_time(self):
        return max(self.left.last_rep_time, self.right.last_rep_time)

    @property
    def last_rep_quality(self):
        winner = self.left if self.left.last_rep_time >= self.right.last_rep_time else self.right
        return winner.last_rep_quality

    @property
    def last_rep_detail(self):
        winner = self.left if self.left.last_rep_time >= self.right.last_rep_time else self.right
        return winner.last_rep_detail

    def update(self, view, results):
        if view != "front":
            # This engine only ever operates in front view. Reset silently on
            # leaving front view so stale mid-cycle state can't leak into a
            # later front-view session.
            if self._last_view == "front":
                self.left  = ArmSingleState("left")
                self.right = ArmSingleState("right")
            self._last_view = view
            return

        self._last_view = view
        left_result  = result_by_side(results, "left")
        right_result = result_by_side(results, "right")

        left_resting  = (left_result  is not None and left_result["elbow_angle"]  >= REP_DOWN_ANGLE)
        right_resting = (right_result is not None and right_result["elbow_angle"] >= REP_DOWN_ANGLE)

        self.left.step(left_result,   other_resting=right_resting)
        self.right.step(right_result, other_resting=left_resting)


class CombinedStatsView:
    """
    Read-only display helper used ONLY for rendering in front view. It merges
    CurlRepCounter's synchronized-rep totals with SingleArmRepCounter's
    alternating-rep totals so the on-screen counters reflect both, without
    either engine ever reading from or writing to the other. Nothing in
    get_skeleton_color() or draw_bottom_status_bar() had to change to accept
    this — it exposes the exact same attribute names those functions already
    read from CurlRepCounter.
    """
    def __init__(self, counter, single_arm_counter):
        self.valid_reps = counter.valid_reps + single_arm_counter.valid_reps
        self.bad_reps   = counter.bad_reps   + single_arm_counter.bad_reps
        # Top-line state/message/started still come from the synchronized
        # engine, since that state machine still drives "get ready / curl up"
        # instructional text.
        self.state   = counter.state
        self.message = counter.message
        self.started = counter.started
        # Whichever engine completed a rep more recently drives the
        # "Last Rep" badge and the skeleton's brief green/red flash — this
        # makes single-arm reps get the same visual feedback as synced reps.
        if single_arm_counter.last_rep_time > counter.last_rep_time:
            self.last_rep_quality = single_arm_counter.last_rep_quality
            self.last_rep_detail  = single_arm_counter.last_rep_detail
            self.last_rep_time    = single_arm_counter.last_rep_time
        else:
            self.last_rep_quality = counter.last_rep_quality
            self.last_rep_detail  = counter.last_rep_detail
            self.last_rep_time    = counter.last_rep_time
# ===========================================================================
# END new single-arm section
# ===========================================================================


def draw_rep_panel(image, counter):
    ih,iw = image.shape[:2]; S=max(ih,iw)/900.0
    sc=max(0.45,0.58*S); tk=max(1,int(2*S)); pad=int(14*S); lg=int(28*S)
    title="LIVE REP COUNT"
    lines=[
        f"Valid reps : {counter.valid_reps}",
        f"Bad reps   : {counter.bad_reps}",
        f"State      : {counter.state}",
    ]
    mw=_text_width(title,sc,tk)
    for t in lines: mw=max(mw,_text_width(t,sc,tk))
    w=mw+pad*2; h=pad*2+lg*(len(lines)+1)
    x=max(10,iw//2-w//2); y=15
    blend_box(image,x,y,w,h,alpha=0.72)
    put_text(image,title,(x+pad,y+pad+int(18*S)),sc,COLOR_TEXT,tk)
    for i,line in enumerate(lines):
        put_text(image,line,(x+pad,y+pad+lg*(i+2)),sc,COLOR_TEXT,tk)

# ---------------------------------------------------------------------------
# New visual helpers  (additive — no analysis logic changed)
# ---------------------------------------------------------------------------
# BGR colors for the dynamic skeleton state
_SKL_BLUE    = (255, 140,  30)   # default / ready (vivid blue)
_SKL_GREEN   = ( 40, 210,  60)   # valid rep / good form
_SKL_YELLOW  = (  0, 215, 255)   # warning form
_SKL_RED     = ( 40,  40, 220)   # bad form / invalid rep
def get_skeleton_color(counter, results, view, single_arm_counter=None):
    """
    Returns the BGR color to paint the skeleton this frame.
    Blue   — not started / resting at DOWN position
    Green  — actively curling with GOOD form, OR 1.2 s hold after a VALID rep
    Yellow — actively curling with WARNING form
    Red    — actively curling with ERROR form, OR 1.2 s hold after a BAD rep
    """
    if not counter.started or counter.state in ("WAITING_SETUP", "WAITING_DOWN"):
        return _SKL_BLUE
    # During active upward curl — show live form color
    if counter.state == "UP_REACHED":
        active = [r for r in results if r is not None]
        if active:
            overall = result_overall_level(view, results)
            if overall == LEVEL_ERROR:   return _SKL_RED
            if overall == LEVEL_WARNING: return _SKL_YELLOW
            return _SKL_GREEN

    if view == "front" and single_arm_counter is not None:
        for arm_state in (single_arm_counter.left, single_arm_counter.right):
            if arm_state.state == "UP_REACHED":
                r = result_by_side(results, arm_state.side)
                if r is not None:
                    if r["elbow_level"] == LEVEL_ERROR or r["spine_level"] == LEVEL_ERROR:
                        return _SKL_RED
                    if r["elbow_level"] == LEVEL_WARNING or r["spine_level"] == LEVEL_WARNING:
                        return _SKL_YELLOW
                    return _SKL_GREEN
    # Brief hold after rep completes (1.2 s) — show last rep color
    hold_duration = 1.2
    if hasattr(counter, "last_rep_time"):
        time_since_rep = time.monotonic() - counter.last_rep_time
        if time_since_rep < hold_duration:
            if counter.last_rep_quality == "BAD":   return _SKL_RED
            if counter.last_rep_quality == "VALID": return _SKL_GREEN
    # DOWN_READY — resting at bottom, waiting for next curl
    return _SKL_BLUE

def draw_angle_label(image, result):
    """
    Draws the elbow angle in a small pill badge just ABOVE the elbow circle.
    Beautiful style: dark semi-transparent pill + white text with shadow.
    """
    if result is None: return
    ih, iw = image.shape[:2]
    S  = max(ih, iw) / 800.0
    er = max(10, int(15*S))          # elbow circle radius (same as draw_pose_only)
    ex, ey = int(result["elbow"][0]), int(result["elbow"][1])
    angle_text = f"{result['elbow_angle']:.0f}\u00b0"
    sc = max(0.38, 0.48*S)
    tk = max(1, int(2*S))
    (tw, th), _ = cv2.getTextSize(angle_text, cv2.FONT_HERSHEY_SIMPLEX, sc, tk)
    px, py = int(8*S), int(5*S)      # pill padding
    pill_w, pill_h = tw + px*2, th + py*2
    pill_x = ex - pill_w//2
    pill_y = ey - er - pill_h - int(6*S)   # above the circle
    # Clamp to frame
    pill_x = max(2, min(pill_x, iw - pill_w - 2))
    pill_y = max(2, min(pill_y, ih - pill_h - 2))
    # Semi-transparent dark pill background
    ov = image.copy()
    cv2.rectangle(ov, (pill_x, pill_y), (pill_x+pill_w, pill_y+pill_h), (15,15,15), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.70, image, 0.30, 0, image)
    # Thin colored border using the elbow's status color
    border_col = result.get("elbow_color", COLOR_GOOD)
    cv2.rectangle(image, (pill_x, pill_y), (pill_x+pill_w, pill_y+pill_h), border_col, 1, cv2.LINE_AA)
    # Text
    tx = pill_x + px
    ty = pill_y + py + th
    put_text(image, angle_text, (tx, ty), sc, COLOR_TEXT, tk)


def draw_bottom_status_bar(image, counter, results, view, tip):
    """
    Single bottom-centre status bar — inspired by squat_analyzer.
    Shows:  [ LIVE STATE ] · [ LAST REP + error ] · TIP
    Replaces the colour-dot legend with a more informative and compact panel.
    """
    ih, iw = image.shape[:2]
    S  = max(ih, iw) / 1100.0
    bar_h = max(80, int(108*S))
    y     = ih - bar_h

    # Dark bar background
    ov = image.copy()
    cv2.rectangle(ov, (0, y), (iw, ih), (10, 10, 10), -1)
    cv2.addWeighted(ov, 0.82, image, 0.18, 0, image)

    sc_big  = max(0.42, 0.56*S)
    sc_mid  = max(0.36, 0.46*S)
    sc_sml  = max(0.30, 0.38*S)
    tk      = max(1, int(2*S))
    row1_y  = y + int(bar_h * 0.33)
    row2_y  = y + int(bar_h * 0.63)
    row3_y  = y + int(bar_h * 0.90)

    # ── Row 1: Live state pill (centred) ───────────────────────────────────
    state = counter.state
    if state in ("WAITING_SETUP", "WAITING_DOWN"):
        live_label = "GET READY  →  Arms down, start position"
        live_col   = COLOR_INFO
    elif state == "DOWN_READY":
        live_label = "READY  →  Curl up!"
        live_col   = COLOR_GOOD
    elif state == "UP_REACHED":
        live_label = "GOOD  →  Lower back down"
        live_col   = COLOR_GOOD
    else:
        live_label = counter.message
        live_col   = COLOR_INFO

    # Override label colour with form quality
    active = [r for r in results if r is not None]
    if active and counter.started:
        overall = result_overall_level(view, results)
        if overall == LEVEL_ERROR:
            live_label = "FIX FORM  →  Error detected"
            live_col   = COLOR_BAD
        elif overall == LEVEL_WARNING:
            live_label = "CHECK FORM  →  Warning"
            live_col   = COLOR_WARN
    (lw, _), _ = cv2.getTextSize(live_label, cv2.FONT_HERSHEY_SIMPLEX, sc_big, tk+1)
    put_text(image, live_label, (iw//2 - lw//2, row1_y), sc_big, live_col, tk+1)
    # ── Row 2: Rep counters + last rep result (centred) ────────────────────
    rep_parts = []
    rep_parts.append((f"Valid: {counter.valid_reps}", _SKL_GREEN))
    rep_parts.append(("  |", COLOR_INFO))
    rep_parts.append((f"  Bad: {counter.bad_reps}", _SKL_RED))
    # Last rep badge — uses stored detail, which persists after results change
    if counter.last_rep_quality == "VALID":
        rep_parts.append(("   ✓ Last Rep: GOOD", _SKL_GREEN))
        if counter.last_rep_detail:
            detail_clipped = fit_text_to_width(
                f" — {counter.last_rep_detail}",
                max(10, iw//2 - int(200*S)), sc_mid, tk)
            rep_parts.append((detail_clipped, COLOR_INFO))
    elif counter.last_rep_quality == "BAD":
        rep_parts.append(("   ✗ Last Rep: BAD", _SKL_RED))
        if counter.last_rep_detail:
            detail_clipped = fit_text_to_width(
                f" — {counter.last_rep_detail}",
                max(10, iw//2 - int(200*S)), sc_mid, tk)
            rep_parts.append((detail_clipped, COLOR_WARN))
    # Measure total width then draw centred
    total_w = sum(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc_mid, tk)[0][0] for t, _ in rep_parts)
    rx = iw//2 - total_w//2
    for text, col in rep_parts:
        put_text(image, text, (rx, row2_y), sc_mid, col, tk)
        rx += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc_mid, tk)[0][0]
    # ── Row 3: Tip (centred, clipped) ──────────────────────────────────────
    pfx = "TIP:"
    pfx_w = _text_width(pfx, sc_sml, tk)
    max_tip_w = iw - pfx_w - int(80*S)
    tip_str = fit_text_to_width(tip, max_tip_w, sc_sml, tk)
    total_tip_w = pfx_w + int(10*S) + _text_width(tip_str, sc_sml, tk)
    tx = iw//2 - total_tip_w//2
    put_text(image, pfx, (tx, row3_y), sc_sml, COLOR_GOOD, tk)
    put_text(image, tip_str, (tx + pfx_w + int(10*S), row3_y), sc_sml, COLOR_TEXT, tk)
# ---------------------------------------------------------------------------
# Stable view tracker  (same logic as video mode)
# ---------------------------------------------------------------------------

class StableViewTracker:
    """
    Locks onto a view ("front" or "side") after lock_after consistent frames,
    then holds that view until the opposite view is seen for unlock_after
    consecutive frames. This prevents flickering on ambiguous frames while
    still allowing genuine side→front and front→side transitions.
    """
    def __init__(self, lock_after=8, unlock_after=15):
        self.lock_after    = lock_after
        self.unlock_after  = unlock_after
        self.locked        = None
        self.candidate     = None
        self.cnt           = 0
        self._opposite_cnt = 0   # consecutive frames showing the opposite view

    def update(self, v):
        if v not in ("front", "side"):
            # Unknown view (body out of frame, rotating, etc.)
            # Don't increment opposite counter — brief occlusion should not trigger unlock.
            return self.locked or "unknown"

        if self.locked is None:
            # Not yet locked — accumulate candidate frames
            if v == self.candidate:
                self.cnt += 1
            else:
                self.candidate = v
                self.cnt = 1
            if self.cnt >= self.lock_after:
                self.locked        = v
                self._opposite_cnt = 0
            return self.locked or v

        # Already locked
        if v == self.locked:
            # Same view — reset opposite counter (brief flips won't accumulate)
            self._opposite_cnt = 0
            return self.locked
        else:
            # Opposite view detected — count toward unlock threshold
            self._opposite_cnt += 1
            if self._opposite_cnt >= self.unlock_after:
                # Sustained new view confirmed — switch lock
                self.locked        = v
                self.candidate     = v
                self.cnt           = self.lock_after   # already confirmed
                self._opposite_cnt = 0
            return self.locked


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    # Accept both:
    #   python bicep_curl_webcam.py 1
    #   python bicep_curl_webcam.py webcam 1
    cam_index = 0
    for arg in sys.argv[1:]:
        try:
            cam_index = int(arg)
            break          # use the first integer argument found
        except ValueError:
            continue       # skip non-integer tokens like "webcam"
    model_path = ensure_model_downloaded()
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera index {cam_index}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {cam_index} opened — {width}x{height}")
    print("Press  Q  or  ESC  to quit.")
    # ── MediaPipe LIVE_STREAM setup ────────────────────────────────────────
    _lock   = threading.Lock()
    _latest = {"points": None, "ts": 0}

    def _result_callback(result, output_image, timestamp_ms):
        if not result.pose_landmarks:
            with _lock:
                _latest["points"] = {}
                _latest["ts"]     = timestamp_ms
            return
        lms = result.pose_landmarks[0]
        pts = extract_points(lms, width, height, vis_thresh=0.45)
        with _lock:
            _latest["points"] = pts
            _latest["ts"]     = timestamp_ms

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.LIVE_STREAM,
        result_callback=_result_callback,
    )

    counter          = CurlRepCounter()
    single_arm_counter = SingleArmRepCounter()   # NEW: independent alternating-arm engine
    side_arm_tracker = StableSideArmTracker()
    flare_stabilizer = FrontElbowFlareStabilizer()
    view_tracker     = StableViewTracker(lock_after=8)

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read error — exiting.")
                break

            # Mirror the frame so the user sees a natural reflection.
            # The flip MUST happen before sending to MediaPipe so that the
            # landmark pixel coordinates match the displayed (flipped) frame.
            frame = cv2.flip(frame, 1)

            timestamp_ms = int(time.monotonic() * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarker.detect_async(mp_image, timestamp_ms)
            with _lock:
                points = _latest["points"]
            annotated = frame.copy()
            if points is None:
                # No detection yet — waiting for first result
                draw_title_pill(annotated, "WAITING FOR POSE...", "top_left")
                draw_bottom_legend(annotated, "Stand in frame so your body is visible.")
            else:
                # ── View detection ─────────────────────────────────────────
                if points:
                    detected_view, _ = detect_view(points)
                else:
                    detected_view = "unknown"
                stable_view = view_tracker.update(detected_view)
                # ── Position gate ──────────────────────────────────────────
                # Use detected_view (per-frame) for the gate so guidance is
                # shown immediately, even before stable_view locks.
                gate_ok, missing = check_position_gate(points, detected_view)
                if not gate_ok:
                    # Gate failing: show guidance overlay, no skeleton
                    draw_position_gate_overlay(annotated, stable_view, missing)
                    counter.update("unknown", [])
                    single_arm_counter.update("unknown", [])   # NEW: keep in sync / reset safely
                else:
                    # Gate passed: run analysis and draw full UI
                    if stable_view == "front":
                        left_result  = check_front_view(points,"left",  stabilizer=flare_stabilizer)
                        right_result = check_front_view(points,"right", stabilizer=flare_stabilizer)
                        results = [left_result, right_result]

                    elif stable_view == "side":
                        left_result  = check_side_view(points,"left")
                        right_result = check_side_view(points,"right")
                        primary_side = side_arm_tracker.update(points)
                        results      = filter_results_by_primary_side(
                            [left_result, right_result], primary_side)
                    else:
                        results = []

                    counter.update(stable_view, results)
                    single_arm_counter.update(stable_view, results)  # NEW: runs alongside, front-view only internally

                    # NEW: build a display-only merged view for front view so
                    # on-screen counts include both engines' reps. Side view
                    # is untouched — it renders straight from `counter`.
                    if stable_view == "front":
                        display_stats = CombinedStatsView(counter, single_arm_counter)
                    else:
                        display_stats = counter

                    # ── Dynamic skeleton color based on rep/form state ─────
                    skel_color = get_skeleton_color(display_stats, results, stable_view, single_arm_counter)

                    # Draw skeleton with dynamic color + angle labels
                    for r in results:
                        draw_pose_only(annotated, r, joint_color_override=skel_color)
                        draw_angle_label(annotated, r)

                    # Build tip text for status bar
                    if stable_view == "side":
                        active_res = [r for r in results if r is not None]
                        if active_res:
                            main_r = active_res[0]
                            for rr in active_res:
                                if level_rank(rr["elbow_level"]) > level_rank(main_r["elbow_level"]):
                                    main_r = rr
                            el = main_r["elbow_level"]
                            sl = main_r["spine_level"]
                            if el in (LEVEL_WARNING, LEVEL_ERROR):
                                tip = side_elbow_correction_tip(main_r) + "."
                            elif sl == LEVEL_ERROR:
                                tip = "Stand upright and avoid leaning during the curl."
                            else:
                                tip = "Keep elbow close to torso and avoid leaning."
                        else:
                            tip = "Move into frame and keep your body visible."
                    elif stable_view == "front":
                        left_r  = result_by_side(results, "left")
                        right_r = result_by_side(results, "right")
                        errors  = front_error_lines(left_r, right_r)
                        overall = result_overall_level(stable_view, results) if results else LEVEL_ERROR
                        if overall == LEVEL_GOOD:
                            tip = "Keep elbows close to your torso and avoid leaning."
                        elif errors:
                            et = " ".join(errors).upper()
                            if "LEFT" in et and "RIGHT" in et and "ELBOW" in et:
                                tip = "Keep both elbows close to your torso."
                            elif "LEFT" in et and "ELBOW" in et:
                                tip = "Tuck your left elbow closer to your torso."
                            elif "RIGHT" in et and "ELBOW" in et:
                                tip = "Tuck your right elbow closer to your torso."
                            elif "SPINE" in et or "LEAN" in et:
                                tip = "Stand upright and avoid leaning during the curl."
                            else:
                                tip = "Fix the highlighted issue and keep your form controlled."
                        else:
                            tip = "Fix the highlighted issue and keep your form controlled."
                    else:
                        tip = "Stand in front or side view."

                    # Draw analysis panels (existing cards — unchanged)
                    if stable_view == "front":
                        draw_front_interface(annotated, results, points)
                    elif stable_view == "side":
                        draw_side_interface(annotated, results)
                    else:
                        draw_title_pill(annotated, "SETUP", "top_left")
                    # Single bottom-centre status bar (replaces draw_rep_panel + draw_awareness_message)
                    draw_bottom_status_bar(annotated, display_stats, results, stable_view, tip)
            cv2.imshow("TRU Motion - Bicep Curl Live", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession complete.")
    print(f"Valid reps : {counter.valid_reps + single_arm_counter.valid_reps}")
    print(f"Bad reps   : {counter.bad_reps + single_arm_counter.bad_reps}")
if __name__ == "__main__":
    main()