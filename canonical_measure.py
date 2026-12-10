"""Canonical-pose true plane-slice girths (Path A).
Input verts should be SMPL vertices in metres (optionally already height-scaled),
y-up by default. Used for Path A measurement after identity-pose rebuild.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import numpy as np
from scipy.spatial import ConvexHull
def slice_loops(verts, faces, y, axis=1):
    """Exact mesh/plane intersection at coordinate ``y`` on ``axis``.
    Returns list of (N, 3) closed polylines (unordered among loops).
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    axis = int(axis)
    d = verts[:, axis] - float(y)
    # Triangles that straddle the plane
    fd = d[faces]
    pos = fd > 0
    neg = fd < 0
    cross = (pos.any(axis=1) & neg.any(axis=1)) | (
        (fd == 0).any(axis=1) & (pos.any(axis=1) | neg.any(axis=1))
    )
    if not np.any(cross):
        return []

    tri = faces[cross]
    # Edge keys -> intersection point
    pts = {}
    adj = {}

    def _edge_key(a, b):
        return (a, b) if a < b else (b, a)

    def _interp(a, b):
        da, db = d[a], d[b]
        # Avoid div0 when both on plane: take midpoint
        if abs(da - db) < 1e-12:
            return 0.5 * (verts[a] + verts[b])
        t = da / (da - db)
        t = float(np.clip(t, 0.0, 1.0))
        return verts[a] + (verts[b] - verts[a]) * t

    def _add_seg(k0, k1, p0, p1):
        pts[k0] = p0
        pts[k1] = p1
        adj.setdefault(k0, set()).add(k1)
        adj.setdefault(k1, set()).add(k0)

    for f in tri:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        edges = ((i0, i1), (i1, i2), (i2, i0))
        hits = []
        for a, b in edges:
            da, db = d[a], d[b]
            if da == 0 and db == 0:
                continue
            if (da > 0) != (db > 0) or da == 0 or db == 0:
                # Crossing or one vertex on plane
                if da == 0 and db == 0:
                    continue
                if da * db > 0:
                    continue
                k = _edge_key(a, b)
                hits.append((k, _interp(a, b)))
        # Dedup keys for this triangle (vertex-on-plane can duplicate)
        uniq = []
        seen = set()
        for k, p in hits:
            if k in seen:
                continue
            seen.add(k)
            uniq.append((k, p))
        if len(uniq) == 2:
            _add_seg(uniq[0][0], uniq[1][0], uniq[0][1], uniq[1][1])

    if not adj:
        return []

    seen = set()
    loops = []
    for start in list(adj.keys()):
        if start in seen:
            continue
        loop_keys = []
        cur = start
        prev = None
        while cur not in seen:
            seen.add(cur)
            loop_keys.append(cur)
            nbrs = [n for n in adj.get(cur, ()) if n != prev]
            if not nbrs:
                break
            # Prefer unseen neighbor
            nxt = None
            for n in nbrs:
                if n not in seen:
                    nxt = n
                    break
            if nxt is None:
                nxt = nbrs[0]
            prev, cur = cur, nxt
            if cur == start:
                break
        if len(loop_keys) >= 3:
            loops.append(np.asarray([pts[k] for k in loop_keys], dtype=np.float64))
    return loops


def _contains(poly2, p):
    """Ray-cast point-in-polygon for 2D poly."""
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(poly2)
    for i in range(n):
        x1, y1 = poly2[i]
        x2, y2 = poly2[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def torso_loop(loops, center_xz, axis=1):
    """Loop that contains the body-axis point in the horizontal plane; else nearest."""
    if not loops:
        return None
    other = [i for i in range(3) if i != int(axis)]
    cx = np.asarray([float(center_xz[0]), float(center_xz[1])], dtype=np.float64)
    for lp in loops:
        if _contains(lp[:, other], cx):
            return lp
    return nearest_loop(loops, cx, axis=axis)


def nearest_loop(loops, center_xz, axis=1):
    """Loop whose 2D centroid is closest to ``center_xz`` (for limbs)."""
    if not loops:
        return None
    other = [i for i in range(3) if i != int(axis)]
    cx = np.asarray([float(center_xz[0]), float(center_xz[1])], dtype=np.float64)
    best, best_d = None, 1e30
    for lp in loops:
        c = lp[:, other].mean(axis=0)
        d = float(np.linalg.norm(c - cx))
        if d < best_d:
            best, best_d = lp, d
    return best


def girth_cm_at_y_near(verts, faces, y, center_xz, axis=1, prefer_torso=True):
    """Plane-slice girth in cm; torso containment or nearest-loop selection."""
    loops = slice_loops(verts, faces, y, axis=axis)
    if prefer_torso:
        lp = torso_loop(loops, center_xz, axis=axis)
    else:
        lp = nearest_loop(loops, center_xz, axis=axis)
    if lp is None:
        return None
    peri_m = hull_perimeter(lp, axis=axis)
    if peri_m is None or peri_m <= 0:
        return None
    return float(peri_m * 100.0)


def hull_perimeter(loop, axis=1):
    """Taut-tape girth: convex-hull perimeter of the planar loop (metres)."""
    loop = np.asarray(loop, dtype=np.float64)
    if loop.shape[0] < 3:
        return None
    other = [i for i in range(3) if i != int(axis)]
    p = loop[:, other]
    if np.linalg.matrix_rank(p - p.mean(axis=0), tol=1e-8) < 2:
        return None
    try:
        h = ConvexHull(p)
    except Exception:
        return None
    q = p[h.vertices]
    return float(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).sum())


def girth_cm_at_y(verts, faces, y, center_xz, axis=1):
    """Horizontal plane-slice girth in cm at height ``y`` (mesh metres)."""
    loops = slice_loops(verts, faces, y, axis=axis)
    lp = torso_loop(loops, center_xz, axis=axis)
    if lp is None:
        return None
    peri_m = hull_perimeter(lp, axis=axis)
    if peri_m is None or peri_m <= 0:
        return None
    return float(peri_m * 100.0)


def torso_profile(verts, faces, y_lo, y_hi, center_xz, n=200, axis=1):
    """Per-height torso metrics: y, perim_m, width_x, depth_z, zmax, zmin."""
    ys = np.linspace(float(y_lo), float(y_hi), int(n))
    rows = []
    for y in ys:
        loops = slice_loops(verts, faces, y, axis=axis)
        lp = torso_loop(loops, center_xz, axis=axis)
        if lp is None:
            rows.append((y, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        peri = hull_perimeter(lp, axis=axis)
        rows.append(
            (
                y,
                peri if peri is not None else np.nan,
                float(np.ptp(lp[:, 0])),
                float(np.ptp(lp[:, 2])),
                float(lp[:, 2].max()),
                float(lp[:, 2].min()),
            )
        )
    return np.asarray(rows, dtype=np.float64)


def dump_torso_profile_csv(path, profile):
    """Write torso_profile array to CSV with header."""
    header = "y,perim,width,depth,zmax,zmin"
    np.savetxt(path, profile, delimiter=",", header=header, comments="")


def _synthetic_ellipsoid_smoke():
    """Sanity: unit sphere approx perimeter ~ 2*pi*r at equator."""
    # Coarse UV sphere
    n_u, n_v = 32, 16
    us = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    vs = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_v)
    verts = []
    for v in vs:
        for u in us:
            verts.append([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)])
    verts = np.asarray(verts, dtype=np.float64)
    faces = []
    for j in range(n_v - 1):
        for i in range(n_u):
            a = j * n_u + i
            b = j * n_u + (i + 1) % n_u
            c = (j + 1) * n_u + i
            d = (j + 1) * n_u + (i + 1) % n_u
            faces.append([a, b, d])
            faces.append([a, d, c])
    faces = np.asarray(faces, dtype=np.int64)
    g = girth_cm_at_y(verts, faces, 0.0, (0.0, 0.0), axis=1)
    expect_cm = 2.0 * np.pi * 100.0  # r=1m -> cm
    err = abs(g - expect_cm) / expect_cm
    print("ellipsoid equator girth_cm=%.4f expect=%.4f rel_err=%.4f%%" % (g, expect_cm, err * 100))
    return err < 0.02


if __name__ == "__main__":
    ok = _synthetic_ellipsoid_smoke()
    raise SystemExit(0 if ok else 1)
