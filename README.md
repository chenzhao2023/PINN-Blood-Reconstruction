# PINN-BloodReconstruction

A physics-informed neural network for reconstructing blood pressure and velocity fields from coronary CTA patches.

## Dataset

```text
data/patches/
├── case01_001.npz
├── case01_002.npz
├── case02_001.npz
└── case03_001.npz
```

Use `<case_id>_<patch_number>.npz` filenames with at least three distinct cases.

| Key | Shape | Description |
| --- | --- | --- |
| `img` | `(D, H, W)` | CTA image (HU) |
| `mask` | `(D, H, W)` | Vessel mask, thresholded at 0.5 |
| `coords` | `(D, H, W, 3)` | x, y, z coordinates (mm) |
| `t` | `(T,)` | Time (s) |
| `p` | `(T, D, H, W)` | CFD pressure (dyn/cm²) |
| `u` | `(T, 3, D, H, W)` | CFD velocity along x, y, z (cm/s) |
| `valid` | Same as `mask` or `p` | Optional CFD mask, positive for valid points |

Use the same patch size and frame count within each batch.

## Files

| File | Purpose |
| --- | --- |
| `dataset.py` | Case splits, point sampling and normalization |
| `model.py` | 3D ResNet, PointNet and regression head |
| `losses.py` | Data loss, Navier–Stokes residuals and pressure metrics |
| `train.py` | Training, validation and testing |

## Usage

```sh
python -m pip install -r requirements.txt
python train.py --patches data/patches --output experiments/baseline
```

