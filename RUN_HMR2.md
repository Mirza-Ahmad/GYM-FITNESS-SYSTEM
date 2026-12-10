# HMR 2.0 backend (4D-Humans)

**Product measure path:** `--backend hmr2 --measure_mode canonical_multiview` only (Path C). Other measure modes and HMR1 are disabled in code.

Optional mesh-recovery backend for this repo. Anthropometry stays in `mesh_measurements.py` (height scale + landmark-ring / band girths).
## Layout
- Vendor code: `vendor/4D-Humans` ([shubham-goel/4D-Humans](https://github.com/shubham-goel/4D-Humans))
- Env: `.venv_hmr2` (Python 3.10, PyTorch) — leave `.venv37` for HMR 2018
- Adapter: `hmr2_backend.py` (YOLO person box + HMR2 predict / rebuild)
- Multi-view: `multiview_fit.py` + `person_masks.py` (shared-β silhouette fit)
- CLI: `inference.py --backend hmr2 --measure_mode canonical_multiview` (product path)
- Standalone API: `api_hmr2.py` (FastAPI on port **8001**, separate from FitnessApp)

## One-time setup
```powershell
cd "D:\TRU Motion Project\third_party\Human-Body-Measurements-using-Computer-Vision"
# Env (if not already created)
py -3.10 -m venv .venv_hmr2
.\.venv_hmr2\Scripts\python.exe -m pip install --upgrade "pip" "wheel" "setuptools<81"
.\.venv_hmr2\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
.\.venv_hmr2\Scripts\python.exe -m pip install -r requirements-hmr2.txt
.\.venv_hmr2\Scripts\python.exe -m pip install -e vendor\4D-Humans --no-deps
# chumpy (if pip wheel failed): install from a local clone with --no-build-isolation
```

### SMPL neutral

Copy `SMPL_NEUTRAL.pkl` to:

`%USERPROFILE%\.cache\4DHumans\data\smpl\SMPL_NEUTRAL.pkl`

(A copy from Focused `common\utils\human_model_files\smpl\` works.)

### HMR2 checkpoint archive (~2.5 GB)

If auto-download fails (SSL), download manually:

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.cache\4DHumans" | Out-Null
curl.exe -L -o "$env:USERPROFILE\.cache\4DHumans\hmr2_data.tar.gz" `
  "https://www.cs.utexas.edu/~pavlakos/4dhumans/hmr2_data.tar.gz"
# File is often a plain .tar (not gzip) despite the .tar.gz name:
.\.venv_hmr2\Scripts\python.exe -c "import tarfile,os; p=os.path.join(os.environ['USERPROFILE'],'.cache','4DHumans','hmr2_data.tar.gz'); tarfile.open(p,'r:').extractall(os.path.dirname(p))"
```

Expected checkpoint:

`%USERPROFILE%\.cache\4DHumans\logs\train\multiruns\hmr2\0\checkpoints\epoch=35-step=1000000.ckpt`

Set `$env:HOME = $env:USERPROFILE` before running so 4D-Humans finds this cache.

## Run

```powershell
cd "D:\TRU Motion Project\third_party\Human-Body-Measurements-using-Computer-Vision"
$env:HOME = $env:USERPROFILE

# Product path: HMR2 + canonical_multiview (Path C)
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\sid1.jpg" `
  -ht 182 --backend hmr2 --measure_mode canonical_multiview --debug_viz
```

<details>
<summary>DISABLED: not part of HMR2 canonical_multiview product path (legacy run examples)</summary>

```powershell
# HMR2 front-only
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  -ht 182 --backend hmr2

# HMR2 front + side (default: shared-beta silhouette fit)
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\sid1.jpg" `
  -ht 182 --backend hmr2

# Legacy beta average (A/B only)
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\sid1.jpg" `
  -ht 182 --backend hmr2 --side_mode beta_avg

# A/B vs HMR 2018 (old env)
.\.venv37\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  -ht 182 --backend hmr1
```

</details>

<details>
<summary>DISABLED: not part of HMR2 canonical_multiview product path (Path A / posed_plane_slice / Path B)</summary>

## Path A canonical measure (comparison only)

Default remains **`posed_legacy`** (posed mesh + landmark-ring hulls). Path A is opt-in for A/B:

1. HMR2 front → `β_front`
2. Rebuild mesh with **identity pose** (not photo pose)
3. Scale to height
4. Girths = true horizontal plane slices at landmark mean-Y; shoulder = tip IDs on that mesh
5. Side image is **ignored** in Path A

```powershell
# Path A only
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  -ht 182.88 --backend hmr2 --measure_mode canonical_path_a

# Side-by-side legacy vs Path A (+ optional torso profile CSV)
.\.venv_hmr2\Scripts\python.exe tools\compare_path_a.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  -ht 182.88 `
  --profile_csv debug_viz\canonical_profile.csv
```

API: optional form field `measure_mode=posed_legacy|canonical_path_a|path_b|posed_plane_slice|canonical_multiview` (default `posed_legacy`). Do **not** switch the product default until a comparison path MAE ≤ legacy on tape.

## Posed plane-slice girths (comparison only)

Opt-in path that **does not** change `posed_legacy`, Path A, or Path B:

1. HMR2 front → **posed** mesh (`β_front`, `θ_front`) — same as legacy
2. Scale to height
3. Shoulder / arm lengths = existing tip + joint math (same as legacy)
4. Girths = true horizontal plane slices (`canonical_measure`)
5. **Waist / hips Y\*** (no hardcoded cm):
   - hips\* = midpoint(`belly` landmark Y, `hips` landmark Y)
   - waist\* = midpoint(argmin girth in [`chest`, hips\*], hips\*)
   - crotch Y detected from profile bifurcation (meta/debug)
   - chest/belly/neck/limbs stay at landmark mean-Y
6. Optional **`--side`**: mesh slice width × side-mask depth → Ramanujan ellipse for waist/hips/chest/belly (front mesh shape unchanged)
7. Limb/neck: reject loops ≫ landmark-ring perimeter → ring fallback
8. Debug: `08b_plane_loops_scaled.obj`, `posed_profile.csv`, `y_star` / `y_crotch` / `y_waist_min` in `index.json`

Validate on **both** front4 (+side4) and Usman front+side before promoting. No per-subject constants.

```powershell
# posed_plane_slice + side depth fusion
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88 --backend hmr2 --measure_mode posed_plane_slice --debug_viz

.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\UsmanTahirFront.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\UsmanTahirSide.jpg" `
  -ht 175.25999 --backend hmr2 --measure_mode posed_plane_slice --debug_viz

# Front legacy vs posed plane-slice (optional --side)
.\.venv_hmr2\Scripts\python.exe tools\compare_posed_plane_slice.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88
```

Default remains **`posed_legacy`**. Promote only if tape MAE on girths ≤ legacy on both subjects.

## Path B freeze-β dual-view (comparison only)

Opt-in dual-view path that **does not** change `posed_legacy` or Path A:

1. HMR2 front + side
2. Path B fit: **freeze front β and front pose**; optimize side pose + cameras only; SVD-project side rotmats onto SO(3)
3. Measure mesh = `rebuild(β_front, θ_front)` + existing posed landmark rings (not identity pose)
4. Requires `--side`
5. Expect `|dBeta|=0` and torso girths ≈ front-only `posed_legacy` (within float noise). Side fit is for `07b_*` debug alignment only — judge rings on `07_final_mesh` / `08_rings_scaled`.

```powershell
# Path B only
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88 --backend hmr2 --measure_mode path_b --debug_viz

# Front-only legacy vs Path B (gate: |dBeta|=0, girth deltas ≈ 0)
.\.venv_hmr2\Scripts\python.exe tools\compare_path_b.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88
```

Default remains **`posed_legacy`**. Path B freeze-β does not beat front-only on tape by itself; keep product default on front-only until a future change improves MAE.

</details>

## Canonical multiview (Path C)

**Product measure path** (`--backend hmr2 --measure_mode canonical_multiview`):

1. HMR2 front + side
2. Regularized shared-β fit: `β_init = 0.5(β_front + β_side)` with strong `‖β − β_init‖²` prior; **both poses frozen**; optimize **β + cams only** (full-crop silhouette; **no** `λ_chest` / chest-band sil)
3. Girth mesh = `rebuild(β*, identity)` + height scale
4. Anatomical Y*: crotch / armpit; mesh girth argmin `y_w0` bounds hips and is stored as debug `y_waist_min` (natural narrowest — does **not** set product waist); **waist\*** (at-navel) = **`belly*`**; side-mask valley is debug `y_waist_photo` only; **hips\*** = profile girth argmax in `[crotch, y_w0]` (seat); **belly\*** / **chest\*** = anterior Z-max bands; mesh-order fail → landmark Y; `waist_source` / `y_waist_min` / `y_waist_photo` in meta
5. **Shoulder** from height-scaled `rebuild(β*, θ_front)` tip landmarks (not identity tips)
6. Torso girths (`chest` / `waist` / `belly` / `hips`) = mesh slice **width × min(mesh depth, side-mask depth)** Ramanujan ellipse (photo may thin; never inflate past mesh depth); limbs/neck stay plane / ring. Missing depths → plane-hull fallback (flagged in `girth_meta`)
7. **Dual waist:** product `waist` = at-navel at `belly*` (red loop may coincide with belly on MeshLab); **`waist_apparel`** = same ellipse fusion at **landmark waist Y** (trouser / apparel band, yellow). Natural narrowest remains in meta as `y_waist_min`. Use MeshLab **`08c_measure_loops_scaled`**
8. Requires `--side`
9. Debug:
   - `06_post` projects posed `β*+θ_front` (not identity)
   - `sil_outside_0/N` = full crop silhouette outside-loss
   - **Overlay mesh:** `07_final_mesh_scaled.obj` (same space as loops)
   - **Measurement loops:** `08c_measure_loops_scaled.obj` (ellipse when fused; convex hull when plane; apparel waist included)
   - **Raw plane loops (debug):** `08b_plane_loops_scaled.obj`
   - **Not for Path C cm:** `08_landmark_rings_unused.obj`; `09_hull_*.png` are landmark-ring hulls
   - `index.json`: `measurement_loops=08c_measure_loops_scaled`, `girth_meta`, `side_fusion`, `y_waist_apparel`, chest hull-vs-ellipse ablation fields

<details>
<summary>DISABLED: not part of product execution docs (duplicate Path C CLI + compare tool; use ## Run)</summary>

```powershell
# Path C only
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88 --backend hmr2 --measure_mode canonical_multiview --debug_viz

.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\UsmanTahirFront.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\UsmanTahirSide.jpg" `
  -ht 175.25999 --backend hmr2 --measure_mode canonical_multiview --debug_viz

# Front-only legacy vs Path C
.\.venv_hmr2\Scripts\python.exe tools\compare_canonical_multiview.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -ht 182.88
```

</details>

Product default is **`canonical_multiview`**. Validate tape MAE on both front4 and Usman against tailor targets when changing Path C math. For terminal runs, use **## Run** above.

## Standalone API (port 8001)

Does **not** change FitnessApp or the CLI. Run only in `.venv_hmr2`. Product measure path: `canonical_multiview`.

```powershell
cd "D:\TRU Motion Project\third_party\Human-Body-Measurements-using-Computer-Vision"
$env:HOME = $env:USERPROFILE
.\.venv_hmr2\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" python-multipart
.\.venv_hmr2\Scripts\uvicorn.exe api_hmr2:app --host 0.0.0.0 --port 8001
```

Use **one worker** (default). Endpoints:

- `GET /health` — liveness
- `POST /measure` — multipart: `front`, `side`, `height`, `height_unit` (`cm` or `in`), optional `debug_viz=true`

```powershell
curl.exe -s http://127.0.0.1:8001/health

curl.exe -s -X POST http://127.0.0.1:8001/measure `
  -F "front=@D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  -F "side=@D:\TRU Motion Project\third_party\Live-Measurements-Api\sid1.jpg" `
  -F "height=182" `
  -F "height_unit=cm" `
  -F "debug_viz=true"
```

Height in inches is converted with `* 2.54` before measurement. API defaults match the CLI: `measure_mode=canonical_multiview`, `fit_steps=80`.

Optional form field `debug_viz=true` writes the same debug folder and returns `debug_dir` in the JSON.

## FitnessApp composition endpoint (port 8000)

Body-type classification via Path C girths (FitnessApp `myenv`). Requires auth (`get_current_user`). Form fields: `front_image`, `side_image`, `height`, `height_unit`, `current_weight`, `current_weight_unit`, `gender`, `age`, `include_debug`.

```powershell
# Start FitnessApp (example): from FitnessApp with myenv uvicorn on :8000
curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/classify-physique-composition" `
  -H "Authorization: Bearer <token>" `
  -F "front_image=@D:\TRU Motion Project\third_party\Live-Measurements-Api\front4.jpg" `
  -F "side_image=@D:\TRU Motion Project\third_party\Live-Measurements-Api\side4.jpg" `
  -F "height=182.88" `
  -F "height_unit=cm" `
  -F "current_weight=80" `
  -F "current_weight_unit=kg" `
  -F "gender=male" `
  -F "age=29" `
  -F "include_debug=true"
```

`include_debug=true` enables Path C `--debug_viz` through `pathc_runner` and returns `path_c_debug_dir` when available.

## Debug visualization (opt-in)

Default is **off**. Does not change measurement math. Writes under `debug_viz/run_YYYYMMDD_HHMMSS/`:

| File | Checkpoint |
|------|------------|
| `01_input_*.jpg` | Input photos |
| `02_yolo_box_*.jpg` | YOLO person boxes |
| `03_mask_full_*.jpg` | YOLO-seg silhouette overlays |
| `04_mask_crop_*.jpg` | Masks in HMR2 crop space |
| `05_mesh_pre_*.jpg` | Pre-fit mesh projection |
| `06_mesh_post_*.jpg` | Post-fit mesh projection |
| `07_final_mesh.obj` | Measurement mesh copy (unscaled) |
| `07_final_mesh_scaled.obj` | Height-scaled mesh (MeshLab overlay with 08b/08c) |
| `08_rings_scaled.obj` | Height-scaled mesh with colored landmark rings |
| `08b_plane_loops_scaled.obj` | Raw plane-slice loops (debug) |
| `08c_measure_loops_scaled.obj` | Path C measure-identity loops (ellipse or hull) |
| `09_hull_*.png` | ConvexHull cross-sections |
| `10_lengths_joints.obj` | Shoulder + arm joint markers |
| `index.json` | Manifest of paths |

Enable dumps with the product **## Run** CLI (`--debug_viz`) or API `debug_viz=true` / composition `include_debug=true`.

<details>
<summary>DISABLED: not part of product execution docs (incomplete CLI; use ## Run)</summary>

```powershell
# CLI
.\.venv_hmr2\Scripts\python.exe inference.py `
  -i "D:\TRU Motion Project\third_party\Live-Measurements-Api\front2.jpg" `
  --side "D:\TRU Motion Project\third_party\Live-Measurements-Api\sid1.jpg" `
  -ht 182 --backend hmr2 --debug_viz
```

</details>

## Shoulder width landmarks

Shoulder width uses outer left/right acromion tip vertex IDs in `data/smpl_slice_landmarks.json` (not the old medial upper-back set). Re-discover tips if SMPL topology changes:

<details>
<summary>DISABLED: not part of product execution docs (shoulder tip rediscovery)</summary>

```powershell
.\.venv_hmr2\Scripts\python.exe tools\pick_shoulder_tip_ids.py `
  --obj "debug_viz\run_YYYYMMDD_HHMMSS\08_rings_scaled.obj"
```

</details>

Then copy `vertex_ids` from `debug_viz/shoulder_tips_picked.json` into `smpl_slice_landmarks.json` / `#Shoulder Width` in `customBodyPoints.txt`.

## Notes

- Person detection for HMR2 uses **YOLOv8n**; silhouettes use **YOLOv8n-seg**.
- Product Path C uses regularized shared-β fit (`fit_shared_beta_regularized`); side image is required.
- `hmr_last_run.json` includes `"backend": "hmr2"`, `"side_mode"`, and `"fit_steps"`.