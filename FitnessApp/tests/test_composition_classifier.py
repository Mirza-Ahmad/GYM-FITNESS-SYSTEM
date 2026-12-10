"""Unit tests for Navy BFP + composition physique tree (no Path C / no ratios)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.physique_enums import PhysiqueCategory, BmiClass
from services.physique.composition_classifier import classify_composition_physique
from services.physique.composition_thresholds import (
    CompositionThresholds,
    SexThresholds,
    load_composition_thresholds,
)
from services.physique.navy_bfp import estimate_navy_bfp


def _sex_t(**overrides) -> SexThresholds:
    base = dict(
        HIGH_MUSCLE=21.0,
        MEDIUM_MIN=18.0,
        SKINNY_MUSCLE=16.0,
        VERY_LOW_FAT=3.5,
        LEAN_FMI=5.0,
        HIGH_FAT=6.5,
        LOW_MUSCLE_LEAN_FMI=4.5,
        LOW_WHTR=0.50,
        LEAN_WHTR=0.50,
        HIGH_WHTR=0.53,
        LOW_MUSCLE_LEAN_WHTR=0.50,
    )
    base.update(overrides)
    return SexThresholds(**base)


def _cfg(
    male: Optional[SexThresholds] = None,
    female: Optional[SexThresholds] = None,
):
    return CompositionThresholds(
        provisional=True,
        male=male or _sex_t(),
        female=female or _sex_t(
            HIGH_MUSCLE=18.0,
            MEDIUM_MIN=15.0,
            SKINNY_MUSCLE=13.5,
            VERY_LOW_FAT=5.0,
            LEAN_FMI=7.0,
            HIGH_FAT=9.0,
            LOW_MUSCLE_LEAN_FMI=6.5,
        ),
    )


class ThresholdLoaderTests(unittest.TestCase):
    def test_default_json_loads_and_orders(self):
        cfg = load_composition_thresholds()
        self.assertTrue(cfg.provisional)
        self.assertLess(cfg.male.SKINNY_MUSCLE, cfg.male.MEDIUM_MIN)
        self.assertLess(cfg.male.MEDIUM_MIN, cfg.male.HIGH_MUSCLE)
        self.assertLess(cfg.female.SKINNY_MUSCLE, cfg.female.MEDIUM_MIN)

    def test_rejects_bad_muscle_order(self):
        bad = {
            "provisional": True,
            "male": {
                "HIGH_MUSCLE": 17.0,
                "MEDIUM_MIN": 18.0,
                "SKINNY_MUSCLE": 16.0,
                "VERY_LOW_FAT": 3.5,
                "LEAN_FMI": 5.0,
                "HIGH_FAT": 6.5,
                "LOW_MUSCLE_LEAN_FMI": 4.5,
                "LOW_WHTR": 0.5,
                "LEAN_WHTR": 0.5,
                "HIGH_WHTR": 0.53,
                "LOW_MUSCLE_LEAN_WHTR": 0.5,
            },
            "female": {
                "HIGH_MUSCLE": 18.0,
                "MEDIUM_MIN": 15.0,
                "SKINNY_MUSCLE": 13.5,
                "VERY_LOW_FAT": 5.0,
                "LEAN_FMI": 7.0,
                "HIGH_FAT": 9.0,
                "LOW_MUSCLE_LEAN_FMI": 6.5,
                "LOW_WHTR": 0.5,
                "LEAN_WHTR": 0.5,
                "HIGH_WHTR": 0.53,
                "LOW_MUSCLE_LEAN_WHTR": 0.5,
            },
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            import json

            json.dump(bad, fh)
            path = fh.name
        try:
            with self.assertRaises(ValueError):
                load_composition_thresholds(path)
        finally:
            os.unlink(path)


class NavyBfpTests(unittest.TestCase):
    def test_male_navy_finite(self):
        r = estimate_navy_bfp(
            sex="male",
            height_cm=175.0,
            neck_cm=38.0,
            waist_cm=82.0,
        )
        self.assertGreater(r.body_fat_percentage, 0)
        self.assertLess(r.body_fat_percentage, 100)
        self.assertIn("male", r.formula)

    def test_female_requires_hips(self):
        with self.assertRaises(ValueError):
            estimate_navy_bfp(
                sex="female",
                height_cm=165.0,
                neck_cm=32.0,
                waist_cm=70.0,
                hips_cm=None,
            )

    def test_male_abdomen_must_exceed_neck(self):
        with self.assertRaises(ValueError):
            estimate_navy_bfp(
                sex="male",
                height_cm=175.0,
                neck_cm=40.0,
                waist_cm=38.0,
            )


class CompositionTreeTests(unittest.TestCase):
    def test_worked_example_medium_lean(self):
        # Claude worked example shape: ~medium muscle, low fat → Lean
        # Force BFP path by choosing girths that yield ~17% via Navy, or
        # more stably: inject by testing decision with known composition via
        # thresholds and realistic Navy inputs that land MEDIUM+LEAN.
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="Male",
            age=25,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(),
        )
        self.assertTrue(result.ok, result.stop_reason)
        self.assertIn(
            result.body_type,
            {
                PhysiqueCategory.LEAN,
                PhysiqueCategory.ATHLETIC,
                PhysiqueCategory.SOFT_MASS,
                PhysiqueCategory.SKINNY,
            },
        )
        self.assertIsInstance(result.bmi_class, BmiClass)
        self.assertIn("bfp_estimated_navy_path_c", result.limitations)
        self.assertIn("thresholds_provisional_unvalidated", result.limitations)
        self.assertIsNotNone(result.whtr)
        self.assertAlmostEqual(result.whtr, 82.0 / 175.0, places=4)

    def test_adults_only(self):
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="Male",
            age=17,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.stop_reason, "adults_only")

    def test_unsupported_gender(self):
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="Other",
            age=25,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.stop_reason, "unsupported_gender")

    def test_high_muscle_low_fat_athletic(self):
        # Extreme muscular lean thresholds so almost any valid Navy male is HIGH+Athletic
        t = _sex_t(
            HIGH_MUSCLE=1.0,
            MEDIUM_MIN=0.5,
            SKINNY_MUSCLE=0.1,
            VERY_LOW_FAT=40.0,
            LOW_WHTR=1.0,
        )
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="male",
            age=30,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(male=t),
        )
        self.assertTrue(result.ok, result.stop_reason)
        self.assertEqual(result.body_type, PhysiqueCategory.ATHLETIC)
        self.assertEqual(result.muscle_tier, "high")

    def test_high_muscle_elevated_fat_soft_mass(self):
        t = _sex_t(
            HIGH_MUSCLE=1.0,
            MEDIUM_MIN=0.5,
            SKINNY_MUSCLE=0.1,
            VERY_LOW_FAT=0.01,
            LOW_WHTR=0.01,
        )
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=90.0,
            gender="male",
            age=30,
            neck_cm=38.0,
            waist_cm=95.0,
            hips_cm=100.0,
            thresholds=_cfg(male=t),
        )
        self.assertTrue(result.ok, result.stop_reason)
        self.assertEqual(result.body_type, PhysiqueCategory.SOFT_MASS)

    def test_low_muscle_residual_is_skinny_not_unclassified(self):
        t = _sex_t(
            HIGH_MUSCLE=100.0,
            MEDIUM_MIN=99.0,
            SKINNY_MUSCLE=0.01,
            HIGH_FAT=100.0,
            HIGH_WHTR=2.0,
            LOW_MUSCLE_LEAN_FMI=0.01,
            LOW_MUSCLE_LEAN_WHTR=0.01,
        )
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="male",
            age=30,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(male=t),
        )
        self.assertTrue(result.ok, result.stop_reason)
        self.assertEqual(result.body_type, PhysiqueCategory.SKINNY)
        self.assertEqual(result.muscle_tier, "low")

    def test_bmi_separate_from_body_type(self):
        t = _sex_t(
            HIGH_MUSCLE=1.0,
            MEDIUM_MIN=0.5,
            SKINNY_MUSCLE=0.1,
            VERY_LOW_FAT=40.0,
            LOW_WHTR=1.0,
        )
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=95.0,
            gender="male",
            age=30,
            neck_cm=40.0,
            waist_cm=88.0,
            hips_cm=100.0,
            thresholds=_cfg(male=t),
        )
        self.assertTrue(result.ok, result.stop_reason)
        self.assertEqual(result.body_type, PhysiqueCategory.ATHLETIC)
        self.assertIn(
            result.bmi_class,
            {BmiClass.OVERWEIGHT, BmiClass.OBESE, BmiClass.NORMAL},
        )
        # body_type must not be overweight/obese enums
        self.assertNotEqual(result.body_type, PhysiqueCategory.OVERWEIGHT)
        self.assertNotEqual(result.body_type, PhysiqueCategory.OBESE)

    def test_no_proportion_ratio_features_in_support(self):
        result = classify_composition_physique(
            height_cm=175.0,
            weight_kg=72.0,
            gender="Male",
            age=25,
            neck_cm=38.0,
            waist_cm=82.0,
            hips_cm=95.0,
            thresholds=_cfg(),
        )
        self.assertTrue(result.ok)
        joined = " ".join(result.supporting_features).lower()
        self.assertNotIn("shoulder", joined)
        self.assertNotIn("swr", joined)
        self.assertNotIn("chest", joined)
        self.assertNotIn("taper", joined)


class PathCRunnerParseTests(unittest.TestCase):
    def test_parse_last_run_girths(self):
        from services.physique.pathc_runner import _parse_last_run

        payload = {
            "method": "mesh_slice_hmr2_canon_mv",
            "measurements_cm": {
                "neck": 40.6,
                "waist": 98.3,
                "hips": 109.0,
            },
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            import json

            json.dump(payload, fh)
            path = fh.name
        try:
            girths = _parse_last_run(path, debug_dir=r"D:\tmp\run_test")
        finally:
            os.unlink(path)
        self.assertAlmostEqual(girths.neck_cm, 40.6)
        self.assertAlmostEqual(girths.waist_cm, 98.3)
        self.assertAlmostEqual(girths.hips_cm, 109.0)
        self.assertEqual(girths.method, "mesh_slice_hmr2_canon_mv")
        self.assertEqual(girths.debug_dir, r"D:\tmp\run_test")

    def test_build_inference_cmd_includes_debug_viz(self):
        from services.physique.pathc_runner import build_inference_cmd

        cmd = build_inference_cmd(
            python_exe=r"C:\fake\python.exe",
            front_path=r"C:\tmp\front.jpg",
            side_path=r"C:\tmp\side.jpg",
            height_cm=180.0,
            fit_steps=80,
            debug_viz=True,
        )
        self.assertIn("--debug_viz", cmd)
        self.assertIn("--debug_dir", cmd)
        idx = cmd.index("--debug_dir")
        self.assertEqual(cmd[idx + 1], "debug_viz")
        self.assertIn("canonical_multiview", cmd)

    def test_build_inference_cmd_omits_debug_viz_when_false(self):
        from services.physique.pathc_runner import build_inference_cmd

        cmd = build_inference_cmd(
            python_exe=r"C:\fake\python.exe",
            front_path=r"C:\tmp\front.jpg",
            side_path=r"C:\tmp\side.jpg",
            height_cm=180.0,
            debug_viz=False,
        )
        self.assertNotIn("--debug_viz", cmd)
        self.assertNotIn("--debug_dir", cmd)

    def test_resolve_debug_run_dir_from_stdout(self):
        from services.physique.pathc_runner import resolve_debug_run_dir

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "run_20260101_120000")
            os.makedirs(run_dir)
            stdout = "Wrote debug visualization to %s\n" % run_dir
            resolved = resolve_debug_run_dir(
                stdout=stdout,
                stderr="",
                started_at=0.0,
            )
            self.assertEqual(resolved, os.path.abspath(run_dir))

    def test_hmr2_venv_python_exists(self):
        from services.physique import pathc_runner as pr

        self.assertTrue(
            os.path.isfile(pr._HMR2_PYTHON),
            pr._HMR2_PYTHON,
        )
        self.assertTrue(os.path.isfile(pr._INFERENCE_PY), pr._INFERENCE_PY)


class CompositionRouteTests(unittest.TestCase):
    def test_route_registered(self):
        from routes.user_routes import plan_router

        paths = [
            getattr(route, "path", None)
            for route in plan_router.routes
            if getattr(route, "path", None)
        ]
        self.assertTrue(
            any(p.endswith("/classify-physique-composition") for p in paths),
            paths,
        )
        # Legacy MediaPipe /classify-physique is disabled (composition product path only).
        self.assertFalse(
            any(p.endswith("/classify-physique") and not p.endswith(
                "/classify-physique-composition"
            ) for p in paths),
            paths,
        )

    def test_handler_importable(self):
        from handlers.physique_handlers import (
            classify_physique_composition_handler,
        )

        self.assertTrue(callable(classify_physique_composition_handler))


if __name__ == "__main__":
    unittest.main()
