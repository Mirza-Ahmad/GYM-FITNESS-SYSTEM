"""HMR 2.0 measurement entrypoint (no TensorFlow dependency).

Product path: measure_mode=canonical_multiview only (HMR2 Path C).
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np

import extract_measurements
import hmr2_backend
import multiview_fit


def _identity_pose_rotmats(n_body=23):
    """SMPL identity global_orient (1,3,3) and body_pose (23,3,3)."""
    I = np.eye(3, dtype=np.float64)
    go = I.reshape(1, 3, 3)
    bp = np.tile(I.reshape(1, 3, 3), (int(n_body), 1, 1))
    return go, bp


# DISABLED: not part of HMR2 canonical_multiview product path
if False:
    import fuse_shape  # noqa: F401  # posed_legacy beta_avg only

    def _run_path_a(front, height, debug_viz, run_dir, front_img, side_ignored=False):
        """Front beta + identity-pose rebuild + canonical plane-slice measure."""
        if side_ignored:
            print(
                "Path A (canonical_path_a): side image ignored; using front beta only"
            )
        else:
            print("Path A (canonical_path_a): front beta + identity-pose measure")
        go, bp = _identity_pose_rotmats(23)
        rebuilt = hmr2_backend.rebuild_mesh(front["betas"], go, bp)
        payload = extract_measurements.extract_measurements(
            height,
            rebuilt["vertices"],
            joints3d=rebuilt["joints3d"],
            method="mesh_slice_hmr2_canonical",
            faces=rebuilt["faces"],
            backend="hmr2",
            canonical=True,
            extra_meta={
                "side_mode": None,
                "fit_steps": 0,
                "measure_mode": "canonical_path_a",
            },
        )
        if debug_viz:
            import debug_visualize

            viz_index = debug_visualize.dump_run(
                run_dir,
                front_img,
                height,
                front,
                rebuilt={
                    "vertices": rebuilt["vertices"],
                    "faces": rebuilt["faces"],
                    "joints3d": rebuilt["joints3d"],
                },
                method="mesh_slice_hmr2_canonical",
            )
            payload = dict(payload)
            payload["debug_dir"] = run_dir
            payload["debug_index"] = viz_index.get("files")
        return payload

    def _run_posed_plane_slice(
        front,
        height,
        debug_viz,
        run_dir,
        front_img,
        side_img=None,
    ):
        """Posed front mesh + plane-slice girths; optional side-depth ellipse fusion."""
        side_mask = None
        if side_img is not None:
            import person_masks

            side_mask = person_masks.mask_person(side_img)
            print(
                "posed_plane_slice: posed mesh + plane girths + side depth fusion"
            )
        else:
            print("posed_plane_slice: posed mesh + horizontal plane-slice girths")
        payload = extract_measurements.extract_measurements(
            height,
            front["vertices"],
            joints3d=front["joints3d"],
            method="mesh_slice_hmr2_posed_plane",
            faces=front["faces"],
            backend="hmr2",
            plane_slice=True,
            side_mask=side_mask,
            extra_meta={
                "side_mode": "depth_ellipse" if side_mask is not None else None,
                "fit_steps": 0,
                "measure_mode": "posed_plane_slice",
            },
        )
        if debug_viz:
            import debug_visualize

            viz_index = debug_visualize.dump_run(
                run_dir,
                front_img,
                height,
                front,
                side_img=side_img,
                rebuilt={
                    "vertices": front["vertices"],
                    "faces": front["faces"],
                    "joints3d": front["joints3d"],
                },
                method="mesh_slice_hmr2_posed_plane",
            )
            payload = dict(payload)
            payload["debug_dir"] = run_dir
            payload["debug_index"] = viz_index.get("files")
        return payload

    def _run_path_b(
        front,
        side_img,
        height,
        fit_steps,
        debug_viz,
        run_dir,
        front_img,
    ):
        """Path B: freeze-beta dual-view; measure rebuild(beta_front, theta_front)."""
        print(
            "Path B (path_b): frozen front beta + front pose; side pose/cams only (steps=%s)"
            % fit_steps
        )
        side = hmr2_backend.predict(side_img)
        fitted = multiview_fit.fit_shared_beta_path_b(
            front_img,
            side_img,
            front,
            side,
            steps=int(fit_steps),
        )
        # Measure mesh: frozen front beta + original front pose (never fitted theta)
        meas_rebuilt = hmr2_backend.rebuild_mesh(
            fitted["betas"], front["global_orient"], front["body_pose"]
        )
        payload = extract_measurements.extract_measurements(
            height,
            meas_rebuilt["vertices"],
            joints3d=meas_rebuilt["joints3d"],
            method="mesh_slice_hmr2_path_b",
            faces=meas_rebuilt["faces"],
            backend="hmr2",
            extra_meta={
                "side_mode": fitted.get("side_mode", "path_b"),
                "fit_steps": fitted.get("fit_steps", 0),
                "fallback": fitted.get("fallback"),
                "mask_coverage_front": fitted.get("mask_coverage_front"),
                "mask_coverage_side": fitted.get("mask_coverage_side"),
                "measure_mode": "path_b",
                "d_beta": fitted.get("d_beta"),
                "body_pose_side_so3_err": fitted.get("body_pose_side_so3_err"),
                "body_pose_side_det_min": fitted.get("body_pose_side_det_min"),
                "body_pose_side_det_max": fitted.get("body_pose_side_det_max"),
                "global_orient_side_so3_err": fitted.get("global_orient_side_so3_err"),
                "global_orient_side_det_min": fitted.get("global_orient_side_det_min"),
                "global_orient_side_det_max": fitted.get("global_orient_side_det_max"),
            },
        )
        if debug_viz:
            import debug_visualize

            viz_index = debug_visualize.dump_run(
                run_dir,
                front_img,
                height,
                front,
                side_img=side_img,
                side_pred=side,
                fitted=fitted,
                rebuilt=meas_rebuilt,
                method="mesh_slice_hmr2_path_b",
            )
            payload = dict(payload)
            payload["debug_dir"] = run_dir
            payload["debug_index"] = viz_index.get("files")
        return payload
# END DISABLED


def _run_canonical_multiview(
    front,
    side_img,
    height,
    fit_steps,
    debug_viz,
    run_dir,
    front_img,
):
    """Path C: regularized shared-beta + identity rebuild + topological Y*."""
    print(
        "canonical_multiview: regularized dual-view beta + identity Y* "
        "+ side-depth ellipse (steps=%s)" % fit_steps
    )
    side = hmr2_backend.predict(side_img)
    fitted = multiview_fit.fit_shared_beta_regularized(
        front_img,
        side_img,
        front,
        side,
        steps=int(fit_steps),
    )
    go, bp = _identity_pose_rotmats(23)
    rebuilt = hmr2_backend.rebuild_mesh(fitted["betas"], go, bp)
    # Shoulder from posed β* + θ_front (not identity tips).
    posed_shoulder = hmr2_backend.rebuild_mesh(
        fitted["betas"], front["global_orient"], front["body_pose"]
    )
    import person_masks

    side_mask = person_masks.mask_person(side_img)
    payload = extract_measurements.extract_measurements(
        height,
        rebuilt["vertices"],
        joints3d=rebuilt["joints3d"],
        method="mesh_slice_hmr2_canon_mv",
        faces=rebuilt["faces"],
        backend="hmr2",
        canonical_multiview=True,
        shoulder_vertices=posed_shoulder["vertices"],
        shoulder_joints3d=posed_shoulder["joints3d"],
        side_mask=side_mask,
        extra_meta={
            "side_mode": "depth_ellipse",
            "fit_steps": fitted.get("fit_steps", 0),
            "fallback": fitted.get("fallback"),
            "mask_coverage_front": fitted.get("mask_coverage_front"),
            "mask_coverage_side": fitted.get("mask_coverage_side"),
            "measure_mode": "canonical_multiview",
            "d_beta": fitted.get("d_beta"),
            "d_beta_init": fitted.get("d_beta_init"),
            "sil_outside_0": fitted.get("sil_outside_0"),
            "sil_outside_N": fitted.get("sil_outside_N"),
            "body_pose_side_so3_err": fitted.get("body_pose_side_so3_err"),
            "body_pose_side_det_min": fitted.get("body_pose_side_det_min"),
            "body_pose_side_det_max": fitted.get("body_pose_side_det_max"),
            "global_orient_side_so3_err": fitted.get("global_orient_side_so3_err"),
            "global_orient_side_det_min": fitted.get("global_orient_side_det_min"),
            "global_orient_side_det_max": fitted.get("global_orient_side_det_max"),
        },
    )
    if debug_viz:
        import debug_visualize

        viz_index = debug_visualize.dump_run(
            run_dir,
            front_img,
            height,
            front,
            side_img=side_img,
            side_pred=side,
            fitted=fitted,
            rebuilt=rebuilt,
            method="mesh_slice_hmr2_canon_mv",
        )
        payload = dict(payload)
        payload["debug_dir"] = run_dir
        payload["debug_index"] = viz_index.get("files")
    return payload


def main_hmr2(
    front_img,
    height,
    side_img=None,
    beta_weight=0.5,
    side_mode="silhouette",
    fit_steps=80,
    debug_viz=False,
    debug_dir="debug_viz",
    measure_mode="canonical_multiview",
):
    """HMR 2.0 measurement entrypoint (PyTorch / 4D-Humans).

    Product measure_mode: canonical_multiview only (Path C).
    Other modes are disabled (see DISABLED blocks in this file).

    debug_viz: when True, dump pre/mid/post checkpoints under debug_dir.
    """
    # beta_weight / side_mode retained for CLI compatibility; unused by Path C.
    _ = beta_weight, side_mode

    run_dir = None
    if debug_viz:
        import debug_visualize

        run_dir = debug_visualize.make_run_dir(debug_dir)

    mode_m = (measure_mode or "canonical_multiview").strip().lower()
    if mode_m != "canonical_multiview":
        raise ValueError(
            "Only measure_mode='canonical_multiview' is enabled "
            "(got %r). Path A/B, posed_plane_slice, and posed_legacy are disabled."
            % measure_mode
        )

    front = hmr2_backend.predict(front_img)

    # Path C: regularized dual-view beta + identity + topological Y*.
    if side_img is None:
        raise ValueError(
            "measure_mode=canonical_multiview requires a side image (--side)"
        )
    return _run_canonical_multiview(
        front,
        side_img,
        height,
        fit_steps,
        debug_viz,
        run_dir,
        front_img,
    )


# DISABLED: not part of HMR2 canonical_multiview product path
# Archived posed_legacy front-only / beta_avg / shared-beta silhouette path
# (former main_hmr2 tail). Re-enable with Path A/B helpers above if needed.
if False:
    def _disabled_posed_legacy_main_tail(
        front,
        height,
        side_img,
        beta_weight,
        side_mode,
        fit_steps,
        debug_viz,
        run_dir,
        front_img,
    ):
        import fuse_shape
        import debug_visualize

        if side_img is None:
            payload = extract_measurements.extract_measurements(
                height,
                front["vertices"],
                joints3d=front["joints3d"],
                method="mesh_slice_hmr2",
                faces=front["faces"],
                backend="hmr2",
                extra_meta={
                    "side_mode": None,
                    "fit_steps": 0,
                    "measure_mode": "posed_legacy",
                },
            )
            if debug_viz:
                viz_index = debug_visualize.dump_run(
                    run_dir,
                    front_img,
                    height,
                    front,
                    rebuilt={
                        "vertices": front["vertices"],
                        "faces": front["faces"],
                        "joints3d": front["joints3d"],
                    },
                    method="mesh_slice_hmr2",
                )
                payload = dict(payload)
                payload["debug_dir"] = run_dir
                payload["debug_index"] = viz_index.get("files")
            return payload

        side = hmr2_backend.predict(side_img)
        mode = (side_mode or "silhouette").strip().lower()

        if mode == "beta_avg":
            print(
                "Using front+side beta fusion with HMR2 (beta_weight=%s)"
                % beta_weight
            )
            fused = fuse_shape.fuse_smpl_params_front_side(
                {
                    "betas": front["betas"],
                    "global_orient": front["global_orient"],
                    "body_pose": front["body_pose"],
                },
                {
                    "betas": side["betas"],
                    "global_orient": side["global_orient"],
                    "body_pose": side["body_pose"],
                },
                beta_weight=beta_weight,
            )
            rebuilt = hmr2_backend.rebuild_mesh(
                fused["betas"], fused["global_orient"], fused["body_pose"]
            )
            payload = extract_measurements.extract_measurements(
                height,
                rebuilt["vertices"],
                joints3d=rebuilt["joints3d"],
                method="mesh_slice_hmr2_front_side",
                faces=rebuilt["faces"],
                backend="hmr2",
                extra_meta={
                    "side_mode": "beta_avg",
                    "fit_steps": 0,
                    "measure_mode": "posed_legacy",
                },
            )
            if debug_viz:
                viz_index = debug_visualize.dump_run(
                    run_dir,
                    front_img,
                    height,
                    front,
                    side_img=side_img,
                    side_pred=side,
                    rebuilt=rebuilt,
                    method="mesh_slice_hmr2_front_side",
                )
                payload = dict(payload)
                payload["debug_dir"] = run_dir
                payload["debug_index"] = viz_index.get("files")
            return payload

        print(
            "Using front+side shared-beta silhouette fit with HMR2 (steps=%s)"
            % fit_steps
        )
        fitted = multiview_fit.fit_shared_beta(
            front_img,
            side_img,
            front,
            side,
            steps=int(fit_steps),
        )
        rebuilt = hmr2_backend.rebuild_mesh(
            fitted["betas"], fitted["global_orient"], fitted["body_pose"]
        )
        method = "mesh_slice_hmr2_multiview"
        if fitted.get("fallback"):
            method = "mesh_slice_hmr2_multiview_fallback_front"
        payload = extract_measurements.extract_measurements(
            height,
            rebuilt["vertices"],
            joints3d=rebuilt["joints3d"],
            method=method,
            faces=rebuilt["faces"],
            backend="hmr2",
            extra_meta={
                "side_mode": fitted.get("side_mode", "silhouette"),
                "fit_steps": fitted.get("fit_steps", 0),
                "fallback": fitted.get("fallback"),
                "mask_coverage_front": fitted.get("mask_coverage_front"),
                "mask_coverage_side": fitted.get("mask_coverage_side"),
                "measure_mode": "posed_legacy",
            },
        )
        if debug_viz:
            viz_index = debug_visualize.dump_run(
                run_dir,
                front_img,
                height,
                front,
                side_img=side_img,
                side_pred=side,
                fitted=fitted,
                rebuilt=rebuilt,
                method=method,
            )
            payload = dict(payload)
            payload["debug_dir"] = run_dir
            payload["debug_index"] = viz_index.get("files")
        return payload
# END DISABLED

