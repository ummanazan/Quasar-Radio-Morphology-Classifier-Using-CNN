# FIRST Radio Morphology Classifier (`AstroHybrid`)

## Modular Deep Learning Pipeline & Interactive Browser Studio for 1.4 GHz Radio Quasar Morphology

![Morphology Showcase Grid](assets/morphology_showcase_grid.png)

This repository provides a complete, reproducible Python pipeline and local browser studio for downloading **FIRST (Faint Images of the Radio Sky at Twenty-Centimeters)** 1.4 GHz survey cutouts, extracting physical 2D Gaussian shape parameters, and classifying radio quasar morphology using a fused Convolutional Neural Network + Multilayer Perceptron architecture (`AstroHybrid`).

By default, the pipeline ships with the frozen, Optuna-tuned baseline checkpoint (`GaussianOn_MinimumLoss_400epochs.pt`) and study database (`GaussOn_MinLoss_400epochs.db`) for immediate out-of-the-box inference. For researchers looking to push classification accuracy further on larger or higher-resolution radio catalogs (such as VLASS), `train_classifier.py` and `streamlined_model.py` also expose modular flags for **inverse hyperbolic sine (`asinh`) flux scaling, `BatchNorm2d` layers, $D_4$ dihedral rotation/flip augmentation, held-out test set evaluation, and automated Optuna hyperparameter search**.

---

## Live Pipeline Diagnostic & Studio Preview

![Pipeline Diagnostic FRII](assets/pipeline_diagnostic_frii.png)

---

## Architecture Overview (`AstroHybrid`)

The classifier fuses spatial convolutional features with parametric elliptical morphology:

```
FIRST 1.4 GHz FITS Cutout (1 arcmin, 33x33 px)
  |
  +---> [Image Branch: 3-Layer CNN]
  |       Conv2d(1->16, 3x3) -> [Optional BatchNorm2d] -> ReLU -> MaxPool2d(2)
  |       Conv2d(16->32, 3x3) -> [Optional BatchNorm2d] -> ReLU -> MaxPool2d(2)
  |       Conv2d(32->64, 3x3) -> [Optional BatchNorm2d] -> ReLU -> MaxPool2d(2)
  |       Flatten() ---> 1024-d spatial embedding
  |
  +---> [Gaussian Branch: Astropy LevMarLSQFitter + MLP]
          Fit 2D Gaussian (amplitude fixed = 1, centered at cutout midpoint)
          Extract [sigma_x, sigma_y, theta] (3 physical shape parameters)
          Linear(3->16) -> ReLU -> Dropout(0.1) -> Linear(16->16) -> ReLU ---> 16-d shape embedding
  |
  +---> [Feature Fusion Head]
          Concat([1024-d CNN, 16-d Gaussian]) -> 1040-d vector
          Linear(1040->64) -> ReLU -> Dropout(p_dropout) -> Linear(64->4) -> Softmax
```

**Supported Output Classes (Fixed Alphabetical Order):**
1. `COMPACT`: Unresolved core-dominated radio sources.
2. `EXTENDED`: Resolved asymmetric or single-lobe extended emission.
3. `FAINT`: Low signal-to-noise detections near the FIRST survey threshold.
4. `FRII`: Classical Fanaroff-Riley Type II edge-brightened double-lobed jets.

---

## Quickstart Tutorial

### Step 1: Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/ummanazan/Quasar-Radio-Morphology-Classifier-Using-CNN.git
cd Quasar-Radio-Morphology-Classifier-Using-CNN
pip install -r requirements.txt
```

### Step 2: Run an Instant Offline Prediction (Bundled Real FIRST Cutouts)

Four real `33x33` FIRST FITS cutouts (`sample_compact.fits`, `sample_extended.fits`, `sample_faint.fits`, `sample_frii.fits`) are bundled in `sample_fits/` so you can test the classifier offline before querying STScI:

```bash
python streamlined_model.py \
  --predict \
  --fits_path sample_fits/sample_frii.fits \
  --model GaussianOn_MinimumLoss_400epochs.pt \
  --output outputs/
```

This prints the predicted class (`FRII`, probability `0.997`), writes the publication-style inset bar plot to `outputs/`, and appends the probability row to `outputs/predictions.csv`:

![Single Target Prediction Output](assets/example_frii_prediction.png)

### Step 3: Launch the Interactive Browser Studio (`dashboard.py`)

To inspect cutouts visually, compare flux normalization modes, drag-and-drop local `.fits` files, or query live coordinates from STScI FIRST in a dark-mode astronomy studio:

```bash
python dashboard.py --port 8765
```

This opens `http://127.0.0.1:8765` in your browser using Python's built-in `http.server` (zero extra GUI packages required). To regenerate the static showcase PNGs in `assets/` from the command line:

```bash
python dashboard.py --generate-assets
```

### Step 4: Predict Live Sky Coordinates from STScI FIRST (`--ra` / `--dec`)

Given any J2000 Right Ascension and Declination in decimal degrees, `FITSDownloader` converts the coordinates to sexagesimal format, downloads the `1.0` arcminute FITS cutout from `sundog.stsci.edu/cgi-bin/firstimage`, generates a percentile-normalized GIF (`outputs/gifs/`), and classifies the source:

```bash
python streamlined_model.py \
  --predict \
  --ra 123.3628833 \
  --dec 10.0734668 \
  --model GaussianOn_MinimumLoss_400epochs.pt \
  --output outputs/
```

To download the FITS and GIF cutouts without running inference:

```bash
python streamlined_model.py --download --ra 123.3628833 --dec 10.0734668 --output outputs/
```

### Step 5: High-Throughput Batch Catalog Classification (`--batch`)

To classify an entire CSV catalog of quasars, pass `--batch` with `--input_csv`. The model weights are loaded once into memory and FITS downloads can be parallelized across worker threads via `--workers`:

```bash
python streamlined_model.py \
  --batch \
  --input_csv catalog.csv \
  --ra_col ra \
  --dec_col dec \
  --model GaussianOn_MinimumLoss_400epochs.pt \
  --output outputs/ \
  --workers 4
```

---

## Retraining & Extending the Model (`train_classifier.py`)

### 1. Reproducing the Baseline Checkpoint
All default CLI flags in `train_classifier.py` match the exact Optuna-tuned parameters used to train `GaussianOn_MinimumLoss_400epochs.pt` (`epochs=500`, `batch_size=8`, `lr=0.00110`, `dropout=0.1106`, `weight_decay=0.09863`, `val_split=0.15`, `seed=42`):

```bash
python train_classifier.py \
  --catalog my_training_data.csv \
  --fits_col fits_cutout_path \
  --label_col morphology_first \
  --out_model reproduced_baseline.pt
```

### 2. Training an Enhanced Next-Generation Model (Recommended for Researchers)
Because the pretrained `GaussianOn_MinimumLoss_400epochs.pt` weights are frozen to preserve exact thesis reproducibility, the enhancement modules added in this repository are **opt-in via CLI flags**. If you are training a new checkpoint from scratch, enable them to improve generalization and dynamic-range stability:

```bash
python train_classifier.py \
  --catalog my_training_data.csv \
  --fits_col fits_cutout_path \
  --label_col morphology_first \
  --out_model astrohybrid_v2_enhanced.pt \
  --normalize asinh \
  --batchnorm \
  --augment \
  --test_split 0.15 \
  --allow_resize
```

When running inference with an enhanced checkpoint in `streamlined_model.py`, pass the matching `--normalize asinh` flag (`--batchnorm` is auto-detected from the saved `state_dict` keys):

```bash
python streamlined_model.py \
  --predict \
  --fits_path sample_fits/sample_frii.fits \
  --model astrohybrid_v2_enhanced.pt \
  --normalize asinh \
  --output outputs/
```

### 3. Automated Optuna Hyperparameter Search (`--tune`)
You can run a fresh Optuna hyperparameter sweep over learning rate, dropout, weight decay, and batch size (optionally logged to a SQLite database) and automatically retrain the best configuration:

```bash
python train_classifier.py \
  --catalog my_training_data.csv \
  --out_model best_tuned_model.pt \
  --normalize asinh \
  --batchnorm \
  --augment \
  --tune \
  --n_trials 40 \
  --study_db custom_optuna_study.db
```

---

## Baseline Results

**Evaluated on `GAUSS=ON` with Best Optuna Hyperparameters (`GaussOn_MinLoss_400epochs.db`):**

- **Loss:** `0.338`
- **Accuracy:** `0.906` (`90.6%`)
- **F1-Macro:** `0.801`
- **F1-Weighted:** `0.901`

| Class     | Precision | Recall | F1-score | Support |
|-----------|-----------|--------|----------|---------|
| COMPACT   | 0.91      | 0.96   | 0.93     | 109     |
| EXTENDED  | 0.70      | 0.62   | 0.66     | 34      |
| FAINT     | 0.98      | 0.99   | 0.98     | 124     |
| FRII      | 0.73      | 0.55   | 0.63     | 20      |

**Tuned Hyperparameters Preserved in Code Defaults:**
- `lr`: `0.00110`
- `weight_decay`: `0.09863`
- `dropout`: `0.11060309102163843`
- `batch_size`: `8`
- `epochs`: `550` (`500` default in CLI)

---

## Known Limitations & Roadmap for Future Contributors

The shipped checkpoint (`GaussianOn_MinimumLoss_400epochs.pt`) represents a fixed undergraduate thesis snapshot. Researchers and contributors building on this work should note the following physical and modeling limitations, along with the tools already built into this codebase to address them:

1. **Unnormalized Raw Flux in the Frozen Baseline Checkpoint (`--normalize none`):**
   - *Limitation:* The original `GaussianOn_MinimumLoss_400epochs.pt` weights were trained on raw FITS flux arrays (in Jy/beam) without `BatchNorm2d`, while only the 2D Gaussian fitter normalized the array to `[0, 1]`. Because radio quasar peak flux densities span orders of magnitude, bright sources dominate convolutional activations.
   - *How to improve:* Train a new checkpoint using `--normalize asinh --batchnorm` in `train_classifier.py`, which applies inverse hyperbolic sine scaling and per-layer batch normalization.
2. **Rotational Sensitivity on Small Minority Classes (`EXTENDED` & `FRII`):**
   - *Limitation:* Radio jet orientation on the sky is physically isotropic, but standard 2D convolution is not rotationally invariant. With only 34 `EXTENDED` and 20 `FRII` support samples in the evaluation split, unaugmented training under-samples jet position angles.
   - *How to improve:* Enable `--augment` in `train_classifier.py`, which applies random $90^\circ$ rotations and flips while analytically updating $(\sigma_x, \sigma_y, \theta)$ in `AstroDataset`, or replace the CNN stem with $E(2)$-steerable group-equivariant convolutions (`e2cnn` / `escnn`).
3. **Single-Component 2D Gaussian Approximation for Multi-Lobed `FRII` Sources:**
   - *Limitation:* Fitting a single 2D Gaussian centered at `(16, 16)` works well for `COMPACT` and slightly resolved `EXTENDED` sources, but well-separated double lobes in `FRII` quasars have a central flux minimum or weak core, causing a single Gaussian fit to lock onto only one lobe or the faint core.
   - *How to improve:* Extend `gaussian_params()` in `streamlined_model.py` to fit a two-component Gaussian mixture or extract image moment invariants (Hu moments, peak-to-integrated flux ratio, and lobe separation distance).
4. **FIRST Survey Angular Resolution Ceiling (`5"` vs. VLASS `2.5"`):**
   - *Limitation:* FIRST operates at `1.4 GHz` with a `5` arcsecond synthesized beam (`1.8"`/pixel on a `33x33` cutout). Compact steep-spectrum sources or sub-galactic jets smaller than `~5"` cannot be resolved by FIRST regardless of neural network architecture.
   - *How to improve:* Pair the `1 arcmin` FIRST cutout with a second channel containing the `2.5"` resolution **VLASS (3 GHz)** cutout using `--cutout_size` and `--allow_resize`.
5. **Validation-Selected Checkpoint Without Nested Cross-Validation:**
   - *Limitation:* The baseline checkpoint was selected by minimum validation loss on a single 85%/15% stratified split.
   - *How to improve:* Pass `--test_split 0.15` in `train_classifier.py` to evaluate on a strictly held-out test split with an automated `scikit-learn` confusion matrix.

---

## Repository Structure & Automated Tests

```
Quasar-Radio-Morphology-Classifier-Using-CNN/
├── assets/                                # Generated showcase figures for README
│   ├── morphology_showcase_grid.png
│   ├── pipeline_diagnostic_frii.png
│   └── example_frii_prediction.png
├── sample_fits/                           # Real 33x33 FIRST FITS cutouts for each class
│   ├── sample_compact.fits
│   ├── sample_extended.fits
│   ├── sample_faint.fits
│   └── sample_frii.fits
├── streamlined_model.py                   # Inference CLI, downloader, & canonical model
├── train_classifier.py                    # Modular training & Optuna tuning CLI
├── dashboard.py                           # Local interactive browser studio & asset generator
├── test_classifier.py                     # Automated unit & regression test suite
├── GaussianOn_MinimumLoss_400epochs.pt    # Pretrained AstroHybrid weights
├── GaussOn_MinLoss_400epochs.db           # Optuna SQLite study database
└── requirements.txt                       # Python package dependencies
```

Run the automated test suite to verify default parameters, checkpoint reproducibility, non-`33x33` cutout standardization, and data augmentation:

```bash
python -m unittest discover -p "test_*.py" -v
```

---

## Citation

If you use this classifier or pipeline in academic work, please cite:

*Umman Azan, 2025. FIRST Hybrid CNN-Gaussian Quasar Morphology Classifier.*

## Contact
Email: umman.azan@columbia.edu & ummanazan@gmail.com
