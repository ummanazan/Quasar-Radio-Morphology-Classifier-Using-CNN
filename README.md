# FIRST Radio Morphology Classifier (`AstroHybrid`)

![Morphology Showcase Grid](assets/morphology_showcase_grid.png)

A Python pipeline that downloads **FIRST** 1.4 GHz radio cutouts for a sky position, validates what comes back, extracts fitted 2D-Gaussian shape features, and classifies the source as `COMPACT`, `EXTENDED`, `FAINT` or `FRII` with a small hybrid CNN + feature model. It also includes a reproducible evaluation script, a flux-robustness stress test, and a local browser studio.

This was my senior research project in Prof. Eilat Glikman's group at Middlebury (2025). Training ran on Middlebury's ADA HPC cluster.

**Headline numbers.** The shipped checkpoint on a held-out test set of 287 sources:

| | |
|---|---|
| Accuracy | **0.920** |
| Macro-F1 | **0.840** |
| Log loss | 0.252 |

Reproduce them with `evaluate.py` (see [Results](#results)).

---

## Quickstart

```bash
git clone https://github.com/ummanazan/Quasar-Radio-Morphology-Classifier-Using-CNN.git
cd Quasar-Radio-Morphology-Classifier-Using-CNN
pip install -r requirements.txt
python -m unittest discover -p "test_*.py" -v      # 10 tests, about 1 s on CPU
```

**Classify a bundled real FIRST cutout (offline):**

```bash
python streamlined_model.py --predict --fits_path sample_fits/sample_frii.fits \
  --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
```

This prints `FRII` (p = 0.997), writes an inset plot to `outputs/`, and appends a row to `outputs/predictions.csv`.

![Single Target Prediction Output](assets/example_frii_prediction.png)

**Classify a live sky position (downloads from STScI):**

```bash
python streamlined_model.py --predict --ra 123.3628833 --dec 10.0734668 \
  --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
```

**Classify a whole catalog** (the model is loaded once; downloads are parallel):

```bash
python streamlined_model.py --batch --input_csv catalog.csv --ra_col ra --dec_col dec \
  --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/ --workers 4
```

**Browser studio** (stdlib `http.server`, no GUI dependencies):

```bash
python dashboard.py --port 8765
```

![Pipeline Diagnostic FRII](assets/pipeline_diagnostic_frii.png)

---

## How the pipeline works

```
RA/Dec ──> FITSDownloader ──> validate (must start with FITS "SIMPLE" header; HTML error pages rejected)
              │                     │
              │                     └─ cache by filename; per-row failures logged and skipped in batch mode
              ▼
     33x33 cutout (1 arcmin, raw Jy/beam) ──> standardize shape (center crop / pad)
              │
              ├──> [Image branch] 3x (Conv3x3 -> [BatchNorm] -> ReLU -> MaxPool) -> 1024-d
              │
              └──> [Shape branch] Astropy LevMar 2D Gaussian fit on the peak-normalized cutout
                                  -> (sigma_x, sigma_y, theta) -> MLP 3->16->16
                                  │
              concat (1040-d) -> Linear 64 -> Dropout -> Linear 4 -> softmax
```

**Design choices:**
- The Gaussian branch gives the network an explicit, physically meaningful elongation and orientation signal that a 33x33 CNN learns poorly from about 1,300 examples.
- These features are scale-invariant: the fit runs on the peak-normalized image, and `test_gaussian_features_are_flux_scale_invariant` checks this.
- Class imbalance (FRII is about 7% of the data) is handled with a `WeightedRandomSampler` rather than loss weights.

---

## Data and training

- **Sample:** quasars from the W2M red/blue quasar catalog, cross-matched to FIRST. That gives 1,908 labeled 33x33 cutouts after filtering (classes with fewer than 4 examples dropped).
- **Split:** stratified 70/15/15, giving **1,334 train / 287 val / 287 test**. The split was frozen to `.npy` files so every model is compared on the same sources.
- **Hyperparameter search:**
  - A 400-task SLURM job array on the ADA cluster. Each task was an Optuna worker running 5 trials against a shared study.
  - Each trial ran up to 400 epochs with a `MedianPruner`.
  - The bundled study database `GaussOn_MinLoss_400epochs.db` records **1,995 trials (1,315 complete, 680 pruned)**.
- **Final model:** retrained with the selected trial's parameters (`lr=0.0011`, `weight_decay=0.0986`, `dropout=0.1106`, `batch=8`) for up to 550 epochs, keeping the best validation-loss epoch. The "400epochs" in the filename refers to the search budget, not the final run.
- **Not redistributed:** the labeled arrays come from the research group's catalog. Evaluation needs the frozen split (`X/G/y_{train,val,test}.npy`), which is available on request, pending my advisor's OK.

---

## Results

```bash
python evaluate.py --model GaussianOn_MinimumLoss_400epochs.pt --npy_dir path/to/NPY_FILES
```

### Shipped checkpoint (`GaussianOn_MinimumLoss_400epochs.pt`, raw flux), held-out test set (n = 287)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| COMPACT | 0.905 | 0.963 | 0.933 | 109 |
| EXTENDED | 0.759 | 0.647 | 0.698 | 34 |
| FAINT | 0.992 | 0.992 | 0.992 | 124 |
| FRII | 0.778 | 0.700 | 0.737 | 20 |
| **Overall** | | | acc **0.920**, macro-F1 **0.840**, weighted-F1 0.917 | 287 |

Confusion matrix (rows = true, cols = predicted; order COMPACT, EXTENDED, FAINT, FRII):

```
[[105   4   0   0]
 [  8  22   0   4]
 [  1   0 123   0]
 [  2   3   1  14]]
```

**Reading it:**
- The errors are almost all EXTENDED vs. COMPACT/FRII. These are physically adjacent classes at FIRST's 5" resolution.
- FAINT is near perfect.
- The two rare classes have wide uncertainty: 20 and 34 test examples.
- A few thesis configurations were compared on this same test set, so treat these numbers as mildly optimistic.

### Flux-scale stress test: the model uses brightness

Morphology should not change if a source is uniformly brighter or fainter. `evaluate.py` multiplies every test cutout by a constant and counts how many predictions change:

| Scale | v1 shipped: accuracy | v1: predictions changed | v2 (asinh + BN): accuracy | v2: predictions changed |
|---|---|---|---|---|
| x0.1 | 0.641 | 35% | 0.871 | 0% |
| x0.5 | 0.815 | 14% | 0.871 | 0% |
| x1 | **0.920** | 0% | 0.871 | 0% |
| x2 | 0.812 | 16% | 0.871 | 0% |
| x10 | 0.244 | 75% | 0.871 | 0% |

**What the stress test shows:**
- The shipped model was trained on raw Jy/beam flux, so absolute brightness leaks into its decision. For example, a FAINT source scaled 10x becomes "FRII".
- **v2** (`astrohybrid_v2_asinh_bn_aug.pt`, trained on the same frozen split, selected on validation, scored on test once) uses per-cutout asinh scaling, BatchNorm, and D4 rotation/flip augmentation. It is invariant by construction.
- But v2 scores **0.871 accuracy / 0.770 macro-F1**: about 5 points lower.
- **Conclusion:** brightness is genuinely informative in this sample. FAINT is partly defined by low flux, and FRII sources skew bright. Removing it costs accuracy. The right next step is to normalize the image *and* pass log peak flux as an explicit feature, so that the dependence is deliberate, visible and testable rather than accidental.
- v2 reused v1's hyperparameters and was trained once (seed 42), so it is a lower bound, not a tuned result.

```bash
python train_classifier.py --npy_dir path/to/NPY_FILES --out_model astrohybrid_v2_asinh_bn_aug.pt \
  --normalize asinh --batchnorm --augment --epochs 500
python evaluate.py --model astrohybrid_v2_asinh_bn_aug.pt --npy_dir path/to/NPY_FILES --normalize asinh
```

---

## Known limitations

- **Brightness dependence** of the shipped checkpoint (above). Use v2 when sources may be calibrated differently from FIRST.
- **One Gaussian per source.** A single 2D Gaussian can lock onto one lobe of a well-separated FRII double. Two-component fits or image moments would help.
- **FIRST resolution (5").** Structure smaller than the beam is invisible to any model. Pairing FIRST with VLASS (2.5") cutouts is the natural extension.
- **Orientation features are not canonicalized.** The fitter's `(sigma_x, sigma_y, theta)` has the usual parameterization ambiguity. Encoding theta as `sin 2θ, cos 2θ` with `sigma_x >= sigma_y` would be cleaner.
- **HPC search.** 400 workers shared one SQLite Optuna store and one "best checkpoint" path. That worked, but SQLite locking is fragile at that concurrency and the shared path meant the file held whichever trial improved last. I retrained from the chosen parameters for that reason. Next time: a server-backed store (Postgres or journal storage) and per-trial checkpoints.

---

## Changelog (November 2026)

- **Corrected the README metrics.** The previous README quoted 0.906 / 0.801 / 0.338, which did not match the shipped checkpoint. The numbers above come from `evaluate.py` on the frozen test split.
- **Fixed an augmentation bug** in `AstroDataset._augment_sample`. For odd 90-degree rotations it both swapped `sigma_x`/`sigma_y` *and* added 90 degrees to `theta`. Those two changes cancel, so the shape features described the *unrotated* source while the image was rotated. `test_augmentation_keeps_features_consistent` refits the Gaussian on augmented images; it fails on the old code and passes now. The shipped checkpoint never used augmentation, so its results are unaffected.
- **Added `evaluate.py`** (metrics, confusion matrix, flux-scale stress test, JSON output) and **`--npy_dir`** frozen-split training.
- **Replaced a misleading test.** It asserted that a synthetic 1 Jy compact blob is classified FRII. It is now an exact regression on the four bundled *real* cutouts, plus feature, augmentation and split-validation tests.
- **Added the v2 checkpoint** and its comparison.

---

## Repository layout

```
streamlined_model.py   inference CLI, FIRST downloader, Gaussian features, AstroHybrid model
train_classifier.py    training (catalog CSV or frozen .npy splits), optional Optuna search
evaluate.py            held-out metrics + flux-scale stress test
dashboard.py           local browser studio and README figure generator
test_classifier.py     unit + regression tests
GaussianOn_MinimumLoss_400epochs.pt   shipped checkpoint (raw flux)
astrohybrid_v2_asinh_bn_aug.pt        v2 checkpoint (use --normalize asinh)
GaussOn_MinLoss_400epochs.db          Optuna study (1,995 trials)
results/                              evaluate.py JSON outputs for both checkpoints
sample_fits/                          four real FIRST cutouts, one per class
```

Tested with Python 3.13, torch 2.9.1 (CPU), astropy 7.1.1, scikit-learn 1.7.2, numpy 2.3.5. `optuna` is needed only for `--tune`.

## Citation

Umman Azan, 2025. *FIRST Hybrid CNN-Gaussian Quasar Morphology Classifier.* Senior research, Middlebury College.

Contact: umman.azan@columbia.edu
