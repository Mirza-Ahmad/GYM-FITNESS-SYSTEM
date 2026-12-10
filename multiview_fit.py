"""Test-time shared-beta multi-view silhouette fit for HMR2.
Optimizes one shared SMPL beta against front + side person masks.
View-specific pose and camera; init beta from front HMR2 only (no averaging).
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import numpy as np
import hmr2_backend
import torch
from hmr2.utils.geometry import perspective_projection
import person_masks
def _to_rotmats(global_orient, body_pose, device):
    import torch
    go = torch.as_tensor(np.asarray(global_orient), dtype=torch.float32, device=device)
    bp = torch.as_tensor(np.asarray(body_pose), dtype=torch.float32, device=device)
    if go.ndim == 2:
        go = go.view(1, 1, 3, 3)
    elif go.ndim == 3:
        go = go.unsqueeze(0)
    if bp.ndim == 3:
        bp = bp.unsqueeze(0)
    elif bp.ndim == 4 and bp.shape[0] != 1:
        bp = bp.unsqueeze(0)
    return go, bp

def _crop_mask_to_hmr(mask_hw, box_center, box_size, image_size):
    """Warp full-image mask into the HMR2 square crop (image_size x image_size)."""
    import cv2
    from hmr2.datasets.utils import generate_image_patch_cv2
    mask = np.asarray(mask_hw, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError("mask must be HxW")
    # 3-channel so generate_image_patch_cv2 path is shared
    mask3 = np.stack([mask, mask, mask], axis=-1)
    cx, cy = float(box_center[0]), float(box_center[1])
    bs = float(box_size)
    patch, _ = generate_image_patch_cv2(
        mask3,
        cx,
        cy,
        bs,
        bs,
        image_size,
        image_size,
        False,
        1.0,
        0,
        border_mode=cv2.BORDER_CONSTANT,
    )
    return (patch[:, :, 0] > 0.5).astype(np.float32)

def _contour_samples(mask_crop, n_samples=256):
    """Sample points on the person silhouette contour in crop pixel coords."""
    import cv2
    m = (np.asarray(mask_crop) > 0.5).astype(np.uint8)
    if m.sum() < 10:
        return np.zeros((0, 2), dtype=np.float32)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    cnt = max(contours, key=lambda c: c.shape[0])
    pts = cnt.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] <= n_samples:
        return pts
    idx = np.linspace(0, pts.shape[0] - 1, n_samples).astype(np.int64)
    return pts[idx]

def _project_verts_crop(verts, cam_t, focal_length, image_size):
    """Project SMPL verts to crop pixel coords (B=1)."""
    if verts.ndim == 2:
        verts = verts.unsqueeze(0)
    if cam_t.ndim == 1:
        cam_t = cam_t.unsqueeze(0)
    fl = focal_length
    if fl.ndim == 1:
        fl = fl.unsqueeze(0)
    center = torch.tensor(
        [[image_size * 0.5, image_size * 0.5]],
        device=verts.device,
        dtype=verts.dtype,
    )
    return perspective_projection(
        verts, translation=cam_t, focal_length=fl, camera_center=center
    )[0]

def _silhouette_outside(verts_2d, mask_t, image_size):
    """Fraction of projected verts that fall outside the crop mask (0=perfect)."""
    import torch.nn.functional as F

    v = verts_2d
    x = (v[:, 0] / (image_size - 1.0)) * 2.0 - 1.0
    y = (v[:, 1] / (image_size - 1.0)) * 2.0 - 1.0
    grid = torch.stack([x, y], dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(mask_t, grid, mode="bilinear", align_corners=True)
    sampled = sampled.view(-1)
    return (1.0 - sampled).clamp(min=0.0).mean()


def _silhouette_loss(verts_2d, mask_t, contour_t, image_size):
    """Bidirectional silhouette loss in crop space (memory-light)."""
    import torch
    # verts_2d: (V, 2) pixel coords
    v = verts_2d
    outside = _silhouette_outside(v, mask_t, image_size)
    # Contour points should be near some projected vertex (coverage)
    cover = verts_2d.new_tensor(0.0)
    if contour_t is not None and contour_t.numel() > 0:
        # (C, 1, 2) - (1, V, 2) -> (C, V)
        d = torch.cdist(contour_t.unsqueeze(0), v.unsqueeze(0))[0]
        cover = d.min(dim=1).values.mean() / float(image_size)
    return outside + 0.5 * cover


# DISABLED: not part of HMR2 canonical_multiview product path (fit_shared_beta legacy silhouette)
if False:
    def fit_shared_beta(
        front_img,
        side_img,
        front_pred,
        side_pred,
        steps=80,
        lr=5e-3,
        lambda_beta=1e-3,
        lambda_pose=1e-2,
        min_mask_coverage=0.01,
    ):
        """Optimize shared beta against front+side masks.
        Returns dict with betas, global_orient (front), body_pose (front), faces,
        fit metadata. Falls back to front_pred mesh fields if masks are unusable.
        """
        import torch
        model, model_cfg = hmr2_backend.load_model()
        device = hmr2_backend._device()
        image_size = int(front_pred.get("image_size") or model_cfg.MODEL.IMAGE_SIZE)
        focal_cfg = float(model_cfg.EXTRA.FOCAL_LENGTH)
        mask_f = person_masks.mask_person(front_img)
        mask_s = person_masks.mask_person(side_img)
        cov_f = person_masks.mask_coverage(mask_f)
        cov_s = person_masks.mask_coverage(mask_s)
        if cov_f < min_mask_coverage or cov_s < min_mask_coverage:
            print(
                "[warn] multiview_fit: poor masks (front=%.4f side=%.4f); "
                "falling back to front-only mesh" % (cov_f, cov_s)
            )
            return {
                "betas": np.asarray(front_pred["betas"], dtype=np.float64).reshape(-1)[:10],
                "global_orient": front_pred["global_orient"],
                "body_pose": front_pred["body_pose"],
                "global_orient_side": side_pred["global_orient"],
                "body_pose_side": side_pred["body_pose"],
                "pred_cam_t_side": side_pred.get("pred_cam_t"),
                "faces": front_pred["faces"],
                "fit_steps": 0,
                "side_mode": "silhouette",
                "fallback": "front_only_poor_mask",
                "mask_coverage_front": cov_f,
                "mask_coverage_side": cov_s,
            }
        crop_f = _crop_mask_to_hmr(
            mask_f, front_pred["box_center"], front_pred["box_size"], image_size
        )
        crop_s = _crop_mask_to_hmr(
            mask_s, side_pred["box_center"], side_pred["box_size"], image_size
        )
        cont_f = _contour_samples(crop_f)
        cont_s = _contour_samples(crop_s)

        mask_f_t = torch.as_tensor(crop_f, dtype=torch.float32, device=device).view(
            1, 1, image_size, image_size
        )
        mask_s_t = torch.as_tensor(crop_s, dtype=torch.float32, device=device).view(
            1, 1, image_size, image_size
        )
        cont_f_t = torch.as_tensor(cont_f, dtype=torch.float32, device=device)
        cont_s_t = torch.as_tensor(cont_s, dtype=torch.float32, device=device)

        # Shared beta from FRONT only
        betas = torch.nn.Parameter(
            torch.as_tensor(
                np.asarray(front_pred["betas"]).reshape(-1)[:10],
                dtype=torch.float32,
                device=device,
            )
        )
        go_f, bp_f = _to_rotmats(front_pred["global_orient"], front_pred["body_pose"], device)
        go_s, bp_s = _to_rotmats(side_pred["global_orient"], side_pred["body_pose"], device)
        go_f = torch.nn.Parameter(go_f.clone())
        bp_f = torch.nn.Parameter(bp_f.clone())
        go_s = torch.nn.Parameter(go_s.clone())
        bp_s = torch.nn.Parameter(bp_s.clone())

        cam_f = torch.nn.Parameter(
            torch.as_tensor(front_pred["pred_cam_t"], dtype=torch.float32, device=device)
        )
        cam_s = torch.nn.Parameter(
            torch.as_tensor(side_pred["pred_cam_t"], dtype=torch.float32, device=device)
        )
        fl = torch.as_tensor([focal_cfg, focal_cfg], dtype=torch.float32, device=device)
        go_f0 = go_f.detach().clone()
        bp_f0 = bp_f.detach().clone()
        go_s0 = go_s.detach().clone()
        bp_s0 = bp_s.detach().clone()

        opt = torch.optim.Adam(
            [betas, go_f, bp_f, go_s, bp_s, cam_f, cam_s], lr=lr
        )
        model.smpl.eval()
        for _ in range(int(steps)):
            opt.zero_grad()
            smpl_f = model.smpl(
                betas=betas.unsqueeze(0),
                global_orient=go_f,
                body_pose=bp_f,
                pose2rot=False,
            )
            smpl_s = model.smpl(
                betas=betas.unsqueeze(0),
                global_orient=go_s,
                body_pose=bp_s,
                pose2rot=False,
            )
            v2d_f = _project_verts_crop(smpl_f.vertices[0], cam_f, fl, image_size)
            v2d_s = _project_verts_crop(smpl_s.vertices[0], cam_s, fl, image_size)
            loss_sil = _silhouette_loss(
                v2d_f, mask_f_t, cont_f_t, image_size
            ) + _silhouette_loss(v2d_s, mask_s_t, cont_s_t, image_size)
            loss_beta = (betas ** 2).mean()
            loss_pose = (
                ((go_f - go_f0) ** 2).mean()
                + ((bp_f - bp_f0) ** 2).mean()
                + ((go_s - go_s0) ** 2).mean()
                + ((bp_s - bp_s0) ** 2).mean()
            )
            loss = loss_sil + float(lambda_beta) * loss_beta + float(lambda_pose) * loss_pose
            loss.backward()
            opt.step()
        betas_np = betas.detach().cpu().numpy().astype(np.float64)
        go_np = go_f.detach().cpu().numpy()
        bp_np = bp_f.detach().cpu().numpy()
        go_s_np = go_s.detach().cpu().numpy()
        bp_s_np = bp_s.detach().cpu().numpy()
        cam_s_np = cam_s.detach().cpu().numpy().astype(np.float64)
        # Squeeze batch dims for rebuild_mesh
        if go_np.ndim == 4 and go_np.shape[0] == 1:
            go_np = go_np[0]
        if bp_np.ndim == 4 and bp_np.shape[0] == 1:
            bp_np = bp_np[0]
        if go_s_np.ndim == 4 and go_s_np.shape[0] == 1:
            go_s_np = go_s_np[0]
        if bp_s_np.ndim == 4 and bp_s_np.shape[0] == 1:
            bp_s_np = bp_s_np[0]
        print(
            "Multi-view shared-beta fit done (steps=%d, mask_cov front=%.3f side=%.3f)"
            % (int(steps), cov_f, cov_s)
        )
        return {
            "betas": betas_np,
            "global_orient": go_np,
            "body_pose": bp_np,
            "global_orient_side": go_s_np,
            "body_pose_side": bp_s_np,
            "pred_cam_t_side": cam_s_np,
            "pred_cam_t_front": cam_f.detach().cpu().numpy().astype(np.float64),
            "faces": front_pred["faces"],
            "fit_steps": int(steps),
            "side_mode": "silhouette",
            "fallback": None,
            "mask_coverage_front": cov_f,
            "mask_coverage_side": cov_s,
        }
# END DISABLED


def _project_so3(R):
    """Project batched rotmats onto SO(3) via SVD (in-place on Parameter data)."""
    import torch

    with torch.no_grad():
        shape = R.shape
        flat = R.detach().reshape(-1, 3, 3)
        u, _, vh = torch.linalg.svd(flat)
        vt = vh
        det = torch.det(torch.matmul(u, vt))
        diag = torch.ones(flat.shape[0], 3, device=R.device, dtype=R.dtype)
        diag[:, 2] = torch.sign(det)
        r = torch.matmul(u * diag.unsqueeze(1), vt)
        R.data.copy_(r.reshape(shape))


def _so3_stats_np(R):
    """Return mean ||R^T R - I||, det min, det max for rotmats."""
    R = np.asarray(R, dtype=np.float64)
    if R.ndim == 2:
        R = R.reshape(1, 3, 3)
    elif R.ndim == 4:
        R = R.reshape(-1, 3, 3)
    elif R.ndim == 3 and R.shape[-2:] == (3, 3):
        pass
    else:
        R = R.reshape(-1, 3, 3)
    I = np.eye(3)
    errs, dets = [], []
    for i in range(R.shape[0]):
        Ri = R[i]
        errs.append(float(np.linalg.norm(Ri.T.dot(Ri) - I)))
        dets.append(float(np.linalg.det(Ri)))
    return float(np.mean(errs)), float(np.min(dets)), float(np.max(dets))


def fit_shared_beta_regularized(
    front_img,
    side_img,
    front_pred,
    side_pred,
    steps=80,
    lr=5e-3,
    lambda_prior=1.0,
    lambda_reg=1e-3,
    lambda_pose=1e-2,
    min_mask_coverage=0.01,
):
    """Canonical-multiview: shared beta with strong pull to front/side average.

    beta_init = 0.5*(beta_front + beta_side). Optimizes shared betas + cameras
    only; front and side poses stay frozen at HMR2 init. Leaves fit_shared_beta /
    Path B untouched. ``lambda_pose`` accepted for call-site compatibility.
    """
    import torch

    del lambda_pose  # poses frozen; kept for call-site compatibility

    model, model_cfg = hmr2_backend.load_model()
    device = hmr2_backend._device()
    image_size = int(front_pred.get("image_size") or model_cfg.MODEL.IMAGE_SIZE)
    focal_cfg = float(model_cfg.EXTRA.FOCAL_LENGTH)
    mask_f = person_masks.mask_person(front_img)
    mask_s = person_masks.mask_person(side_img)
    cov_f = person_masks.mask_coverage(mask_f)
    cov_s = person_masks.mask_coverage(mask_s)
    beta_front_np = np.asarray(front_pred["betas"], dtype=np.float64).reshape(-1)[:10]
    beta_side_np = np.asarray(side_pred["betas"], dtype=np.float64).reshape(-1)[:10]
    beta_init_np = 0.5 * (beta_front_np + beta_side_np)

    def _fallback_payload():
        return {
            "betas": beta_front_np.copy(),
            "beta_init": beta_init_np.copy(),
            "global_orient": front_pred["global_orient"],
            "body_pose": front_pred["body_pose"],
            "global_orient_side": side_pred["global_orient"],
            "body_pose_side": side_pred["body_pose"],
            "pred_cam_t_side": side_pred.get("pred_cam_t"),
            "pred_cam_t_front": front_pred.get("pred_cam_t"),
            "faces": front_pred["faces"],
            "fit_steps": 0,
            "side_mode": "canonical_multiview",
            "fallback": "front_only_poor_mask",
            "mask_coverage_front": cov_f,
            "mask_coverage_side": cov_s,
            "d_beta": 0.0,
            "d_beta_init": float(np.linalg.norm(beta_front_np - beta_init_np)),
            "sil_outside_0": None,
            "sil_outside_N": None,
            "body_pose_side_so3_err": 0.0,
            "body_pose_side_det_min": 1.0,
            "body_pose_side_det_max": 1.0,
            "global_orient_side_so3_err": 0.0,
            "global_orient_side_det_min": 1.0,
            "global_orient_side_det_max": 1.0,
        }

    if cov_f < min_mask_coverage or cov_s < min_mask_coverage:
        print(
            "[warn] canonical_multiview fit: poor masks (front=%.4f side=%.4f); "
            "falling back to front-only beta" % (cov_f, cov_s)
        )
        return _fallback_payload()

    crop_f = _crop_mask_to_hmr(
        mask_f, front_pred["box_center"], front_pred["box_size"], image_size
    )
    crop_s = _crop_mask_to_hmr(
        mask_s, side_pred["box_center"], side_pred["box_size"], image_size
    )
    cont_f = _contour_samples(crop_f)
    cont_s = _contour_samples(crop_s)

    mask_f_t = torch.as_tensor(crop_f, dtype=torch.float32, device=device).view(
        1, 1, image_size, image_size
    )
    mask_s_t = torch.as_tensor(crop_s, dtype=torch.float32, device=device).view(
        1, 1, image_size, image_size
    )
    cont_f_t = torch.as_tensor(cont_f, dtype=torch.float32, device=device)
    cont_s_t = torch.as_tensor(cont_s, dtype=torch.float32, device=device)

    betas = torch.nn.Parameter(
        torch.as_tensor(beta_init_np, dtype=torch.float32, device=device)
    )
    beta_init_t = torch.as_tensor(beta_init_np, dtype=torch.float32, device=device)

    go_f, bp_f = _to_rotmats(front_pred["global_orient"], front_pred["body_pose"], device)
    go_s, bp_s = _to_rotmats(side_pred["global_orient"], side_pred["body_pose"], device)
    # Freeze both poses (measurement uses identity; silhouette uses HMR2 pose).
    go_f = go_f.detach()
    bp_f = bp_f.detach()
    go_s = go_s.detach()
    bp_s = bp_s.detach()

    cam_f = torch.nn.Parameter(
        torch.as_tensor(front_pred["pred_cam_t"], dtype=torch.float32, device=device)
    )
    cam_s = torch.nn.Parameter(
        torch.as_tensor(side_pred["pred_cam_t"], dtype=torch.float32, device=device)
    )
    fl = torch.as_tensor([focal_cfg, focal_cfg], dtype=torch.float32, device=device)

    def _sil_outside(betas_t, cam_ft, cam_st):
        smpl_f = model.smpl(
            betas=betas_t.unsqueeze(0),
            global_orient=go_f,
            body_pose=bp_f,
            pose2rot=False,
        )
        smpl_s = model.smpl(
            betas=betas_t.unsqueeze(0),
            global_orient=go_s,
            body_pose=bp_s,
            pose2rot=False,
        )
        v2d_f = _project_verts_crop(smpl_f.vertices[0], cam_ft, fl, image_size)
        v2d_s = _project_verts_crop(smpl_s.vertices[0], cam_st, fl, image_size)
        out_f = _silhouette_outside(v2d_f, mask_f_t, image_size)
        out_s = _silhouette_outside(v2d_s, mask_s_t, image_size)
        return out_f + out_s

    model.smpl.eval()
    with torch.no_grad():
        sil_outside_0 = float(
            _sil_outside(betas.detach(), cam_f.detach(), cam_s.detach()).item()
        )

    opt = torch.optim.Adam([betas, cam_f, cam_s], lr=lr)
    for _ in range(int(steps)):
        opt.zero_grad()
        smpl_f = model.smpl(
            betas=betas.unsqueeze(0),
            global_orient=go_f,
            body_pose=bp_f,
            pose2rot=False,
        )
        smpl_s = model.smpl(
            betas=betas.unsqueeze(0),
            global_orient=go_s,
            body_pose=bp_s,
            pose2rot=False,
        )
        v2d_f = _project_verts_crop(smpl_f.vertices[0], cam_f, fl, image_size)
        v2d_s = _project_verts_crop(smpl_s.vertices[0], cam_s, fl, image_size)
        loss_sil = _silhouette_loss(
            v2d_f, mask_f_t, cont_f_t, image_size
        ) + _silhouette_loss(v2d_s, mask_s_t, cont_s_t, image_size)
        loss_prior = ((betas - beta_init_t) ** 2).mean()
        loss_reg = (betas ** 2).mean()
        loss = (
            loss_sil
            + float(lambda_prior) * loss_prior
            + float(lambda_reg) * loss_reg
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        sil_outside_N = float(
            _sil_outside(betas.detach(), cam_f.detach(), cam_s.detach()).item()
        )

    betas_np = betas.detach().cpu().numpy().astype(np.float64)
    go_np = go_f.detach().cpu().numpy()
    bp_np = bp_f.detach().cpu().numpy()
    go_s_np = go_s.detach().cpu().numpy()
    bp_s_np = bp_s.detach().cpu().numpy()
    cam_s_np = cam_s.detach().cpu().numpy().astype(np.float64)
    cam_f_np = cam_f.detach().cpu().numpy().astype(np.float64)
    if go_np.ndim == 4 and go_np.shape[0] == 1:
        go_np = go_np[0]
    if bp_np.ndim == 4 and bp_np.shape[0] == 1:
        bp_np = bp_np[0]
    if go_s_np.ndim == 4 and go_s_np.shape[0] == 1:
        go_s_np = go_s_np[0]
    if bp_s_np.ndim == 4 and bp_s_np.shape[0] == 1:
        bp_s_np = bp_s_np[0]

    d_beta = float(np.linalg.norm(betas_np - beta_front_np))
    d_beta_init = float(np.linalg.norm(betas_np - beta_init_np))
    bp_err, bp_dmin, bp_dmax = _so3_stats_np(bp_s_np)
    go_err, go_dmin, go_dmax = _so3_stats_np(go_s_np)

    print(
        "Canonical-multiview regularized-beta fit done "
        "(steps=%d, mask_frac front=%.3f side=%.3f, sil_out 0=%.4f N=%.4f, "
        "|dBeta|=%.4f, |dBeta_init|=%.4f)"
        % (
            int(steps),
            cov_f,
            cov_s,
            sil_outside_0,
            sil_outside_N,
            d_beta,
            d_beta_init,
        )
    )
    return {
        "betas": betas_np,
        "beta_init": beta_init_np.copy(),
        "global_orient": go_np,
        "body_pose": bp_np,
        "global_orient_side": go_s_np,
        "body_pose_side": bp_s_np,
        "pred_cam_t_side": cam_s_np,
        "pred_cam_t_front": cam_f_np,
        "faces": front_pred["faces"],
        "fit_steps": int(steps),
        "side_mode": "canonical_multiview",
        "fallback": None,
        "mask_coverage_front": cov_f,
        "mask_coverage_side": cov_s,
        "d_beta": d_beta,
        "d_beta_init": d_beta_init,
        "sil_outside_0": sil_outside_0,
        "sil_outside_N": sil_outside_N,
        "body_pose_side_so3_err": bp_err,
        "body_pose_side_det_min": bp_dmin,
        "body_pose_side_det_max": bp_dmax,
        "global_orient_side_so3_err": go_err,
        "global_orient_side_det_min": go_dmin,
        "global_orient_side_det_max": go_dmax,
    }


# DISABLED: not part of HMR2 canonical_multiview product path (fit_shared_beta_path_b)
if False:
    def fit_shared_beta_path_b(
        front_img,
        side_img,
        front_pred,
        side_pred,
        steps=80,
        lr=5e-3,
        lambda_beta=None,
        lambda_pose=1e-2,
        min_mask_coverage=0.01,
    ):
        """Path B: freeze front beta + front pose; fit side pose + cameras only.

        Beta is never updated (measures match front-only shape). Side rotmats are
        SVD-projected onto SO(3) after each step for debug alignment. Leaves legacy
        fit_shared_beta unchanged. ``lambda_beta`` is accepted but ignored.
        """
        import torch

        del lambda_beta  # frozen-beta Path B; kept for call-site compatibility

        model, model_cfg = hmr2_backend.load_model()
        device = hmr2_backend._device()
        image_size = int(front_pred.get("image_size") or model_cfg.MODEL.IMAGE_SIZE)
        focal_cfg = float(model_cfg.EXTRA.FOCAL_LENGTH)
        mask_f = person_masks.mask_person(front_img)
        mask_s = person_masks.mask_person(side_img)
        cov_f = person_masks.mask_coverage(mask_f)
        cov_s = person_masks.mask_coverage(mask_s)
        beta_front_np = np.asarray(front_pred["betas"], dtype=np.float64).reshape(-1)[:10]
        if cov_f < min_mask_coverage or cov_s < min_mask_coverage:
            print(
                "[warn] path_b fit: poor masks (front=%.4f side=%.4f); "
                "falling back to front-only beta" % (cov_f, cov_s)
            )
            return {
                "betas": beta_front_np.copy(),
                "global_orient": front_pred["global_orient"],
                "body_pose": front_pred["body_pose"],
                "global_orient_side": side_pred["global_orient"],
                "body_pose_side": side_pred["body_pose"],
                "pred_cam_t_side": side_pred.get("pred_cam_t"),
                "pred_cam_t_front": front_pred.get("pred_cam_t"),
                "faces": front_pred["faces"],
                "fit_steps": 0,
                "side_mode": "path_b",
                "fallback": "front_only_poor_mask",
                "mask_coverage_front": cov_f,
                "mask_coverage_side": cov_s,
                "d_beta": 0.0,
                "body_pose_side_so3_err": 0.0,
                "body_pose_side_det_min": 1.0,
                "body_pose_side_det_max": 1.0,
                "global_orient_side_so3_err": 0.0,
                "global_orient_side_det_min": 1.0,
                "global_orient_side_det_max": 1.0,
            }

        crop_f = _crop_mask_to_hmr(
            mask_f, front_pred["box_center"], front_pred["box_size"], image_size
        )
        crop_s = _crop_mask_to_hmr(
            mask_s, side_pred["box_center"], side_pred["box_size"], image_size
        )
        cont_f = _contour_samples(crop_f)
        cont_s = _contour_samples(crop_s)

        mask_f_t = torch.as_tensor(crop_f, dtype=torch.float32, device=device).view(
            1, 1, image_size, image_size
        )
        mask_s_t = torch.as_tensor(crop_s, dtype=torch.float32, device=device).view(
            1, 1, image_size, image_size
        )
        cont_f_t = torch.as_tensor(cont_f, dtype=torch.float32, device=device)
        cont_s_t = torch.as_tensor(cont_s, dtype=torch.float32, device=device)

        # Freeze front beta — never an Adam parameter
        betas = torch.as_tensor(
            beta_front_np, dtype=torch.float32, device=device
        ).detach()

        go_f, bp_f = _to_rotmats(front_pred["global_orient"], front_pred["body_pose"], device)
        go_s, bp_s = _to_rotmats(side_pred["global_orient"], side_pred["body_pose"], device)
        # Freeze front pose
        go_f = go_f.detach()
        bp_f = bp_f.detach()
        go_s = torch.nn.Parameter(go_s.clone())
        bp_s = torch.nn.Parameter(bp_s.clone())

        cam_f = torch.nn.Parameter(
            torch.as_tensor(front_pred["pred_cam_t"], dtype=torch.float32, device=device)
        )
        cam_s = torch.nn.Parameter(
            torch.as_tensor(side_pred["pred_cam_t"], dtype=torch.float32, device=device)
        )
        fl = torch.as_tensor([focal_cfg, focal_cfg], dtype=torch.float32, device=device)
        go_s0 = go_s.detach().clone()
        bp_s0 = bp_s.detach().clone()

        opt = torch.optim.Adam([go_s, bp_s, cam_f, cam_s], lr=lr)
        model.smpl.eval()
        for _ in range(int(steps)):
            opt.zero_grad()
            smpl_f = model.smpl(
                betas=betas.unsqueeze(0),
                global_orient=go_f,
                body_pose=bp_f,
                pose2rot=False,
            )
            smpl_s = model.smpl(
                betas=betas.unsqueeze(0),
                global_orient=go_s,
                body_pose=bp_s,
                pose2rot=False,
            )
            v2d_f = _project_verts_crop(smpl_f.vertices[0], cam_f, fl, image_size)
            v2d_s = _project_verts_crop(smpl_s.vertices[0], cam_s, fl, image_size)
            loss_sil = _silhouette_loss(
                v2d_f, mask_f_t, cont_f_t, image_size
            ) + _silhouette_loss(v2d_s, mask_s_t, cont_s_t, image_size)
            loss_pose = ((go_s - go_s0) ** 2).mean() + ((bp_s - bp_s0) ** 2).mean()
            loss = loss_sil + float(lambda_pose) * loss_pose
            loss.backward()
            opt.step()
            _project_so3(go_s)
            _project_so3(bp_s)

        betas_np = beta_front_np.copy()
        go_np = go_f.detach().cpu().numpy()
        bp_np = bp_f.detach().cpu().numpy()
        go_s_np = go_s.detach().cpu().numpy()
        bp_s_np = bp_s.detach().cpu().numpy()
        cam_s_np = cam_s.detach().cpu().numpy().astype(np.float64)
        cam_f_np = cam_f.detach().cpu().numpy().astype(np.float64)
        if go_np.ndim == 4 and go_np.shape[0] == 1:
            go_np = go_np[0]
        if bp_np.ndim == 4 and bp_np.shape[0] == 1:
            bp_np = bp_np[0]
        if go_s_np.ndim == 4 and go_s_np.shape[0] == 1:
            go_s_np = go_s_np[0]
        if bp_s_np.ndim == 4 and bp_s_np.shape[0] == 1:
            bp_s_np = bp_s_np[0]

        d_beta = 0.0
        bp_err, bp_dmin, bp_dmax = _so3_stats_np(bp_s_np)
        go_err, go_dmin, go_dmax = _so3_stats_np(go_s_np)

        print(
            "Path B freeze-beta fit done (steps=%d, mask_cov front=%.3f side=%.3f, "
            "|dBeta|=%.4f, side_pose det=[%.4f,%.4f])"
            % (int(steps), cov_f, cov_s, d_beta, bp_dmin, bp_dmax)
        )
        return {
            "betas": betas_np,
            "global_orient": go_np,
            "body_pose": bp_np,
            "global_orient_side": go_s_np,
            "body_pose_side": bp_s_np,
            "pred_cam_t_side": cam_s_np,
            "pred_cam_t_front": cam_f_np,
            "faces": front_pred["faces"],
            "fit_steps": int(steps),
            "side_mode": "path_b",
            "fallback": None,
            "mask_coverage_front": cov_f,
            "mask_coverage_side": cov_s,
            "d_beta": d_beta,
            "body_pose_side_so3_err": bp_err,
            "body_pose_side_det_min": bp_dmin,
            "body_pose_side_det_max": bp_dmax,
            "global_orient_side_so3_err": go_err,
            "global_orient_side_det_min": go_dmin,
            "global_orient_side_det_max": go_dmax,
        }# END DISABLED

