# FIRST Radio Morphology Classifier

## Modular, All-in-One Deep Learning Pipeline

This repository provides a fully self-contained Python pipeline for downloading FIRST radio survey image cutouts, extracting Gaussian morphological features, and classifying radio sources using a pretrained deep learning model (AstroHybrid, use_gauss=True). The system is built for reproducibility and ease of use: users can predict single or catalog targets, re-download FIRST FITS cutouts, or retrain the model from scratch.

---

## Overview

The classifier is built around the `AstroHybrid` model architecture. This architecture fuses two complementary signals:

1. **Image Branch (CNN)**
   - Processes the 1 arcminute (approx. 33×33) FIRST cutout using a three‑layer convolutional neural network.
   - The CNN compresses image structure into a 1024‑dimensional representation.

2. **Gaussian Feature Branch (MLP)**
   - Fits a 2D Gaussian to the radio source brightness distribution, extracting:
     - σx (width)
     - σy (height)
     - θ (rotation angle)
   - These three physically meaningful shape parameters are passed through a multilayer perceptron.

3. **Fusion Layer**
   - Concatenates the CNN and Gaussian features and outputs class scores.

**Supported output classes (fixed order):**

COMPACT
EXTENDED
FAINT
FRII


---

## Key Features

### FITS Downloader

- Uses the FIRST cutout server at STScI (sundog.stsci.edu) with /cgi-bin/firstimage endpoint.
- Given RA and Dec in decimal degrees, the downloader:
  - Converts to sexagesimal format
  - Requests the FITS cutout via HTTPS
  - Saves the FITS file locally
  - Converts the FITS array to a color GIF (percentile normalization and colormap)
  - Logs output resolution for sanity checking

### Gaussian Feature Extraction

- Uses `astropy.modeling` to fit a 2D Gaussian:
  - Amplitude fixed at 1 (stability)
  - Initial centroid at the center of the cutout
  - Outputs σx, σy, θ (input for model)

### Model Prediction

- FITS is loaded and sanitized
- Gaussian parameters are extracted
- Arrays are reshaped as model input
- The pretrained `.pt` checkpoint is loaded into the `AstroHybrid` model
- Prediction probabilities are computed using softmax
- The predicted class and likelihoods are returned

### Batch Prediction

- Any CSV containing RA and Dec columns can be used
- Default columns: `ra`, `dec` (override with `--ra_col`, `--dec_col`)
- For each row:
  - FITS is downloaded
  - Prediction and Gaussian extraction are performed
  - PNG bar chart is written
  - Row is appended to `outputs/predictions.csv`
- Errors in individual rows do not stop the batch

### Output Artifacts

- FITS file
- GIF visualization
- PNG probability bar chart
- CSV row: RA, Dec, predicted class, probabilities

---

## File Descriptions

### `streamlined_model.py`
- Model definition (`AstroHybrid`)
- FITS downloader (`FITSDownloader`)
- GIF generation, Gaussian extraction
- Single/batch prediction CLI
- PNG and CSV output
- All logic in one place for reproducibility

### `train_classifier.py`
- Standalone training pipeline
- Catalog ingestion (CSV with FITS paths and labels)
- Gaussian extraction per cutout
- Weighted random sampling for class imbalance
- Outputs a `.pt` checkpoint compatible with the main script

### `requirements.txt`
- Lists required Python packages for the classifier.
  - Install with:
    ```
    pip install -r requirements.txt
    ```

### Model Checkpoint (`.pt`)
- Trained PyTorch state_dict matching the `AstroHybrid` architecture (`GaussianOn_MinimumLoss_400epochs.pt` recommended).
- Required for predictions.

---

## Installation

Clone or download this repository, then install the required packages:

pip install -r requirements.txt

If GPU acceleration is desired, install the appropriate CUDA-enabled PyTorch version.

---

## Reproducible Model & Custom Training

This repository is optimized for **reproducibility and efficiency**. By default, the main classifier pipeline (`streamlined_model.py`) is set up to use a **pre-trained "Gauss On" model** with its corresponding saved `.pt` checkpoint and database files. This allows for instant predictions on new sources without any re-training or hyperparameter search, saving substantial time for users who want out-of-the-box performance.

> **Note:**  
> The provided pipeline only supports the "Gauss On" model (i.e., using Gaussian shape features in the classification) due to its superior performance and reliability in previous experiments.

### Custom Model Training

If you want to **train your own model** with custom data or hyperparameters, you can do so by modifying the `train_classifier.py` file.


---

## Usage

### Predict a single RA/Dec

**Command:** python streamlined_model.py --predict --ra [RA_VALUE] --dec [DEC_VALUE] --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

- Downloads the FIRST cutout
- Generates a GIF
- Extracts Gaussian features
- Runs the trained model
- Produces a PNG bar chart
- Appends results to `outputs/predictions.csv`

---

### If using FITS file from Local directory:

**Command:** python streamlined_model.py --predict --fits_path ./[PATH_TO_FOLDER]/[FITS_FILENAME].fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

For example:

python streamlined_model.py --predict --fits_path /home/uazan/SeniorResearch/Fall2025/FIRST_FitstoGIFGrabber_Azan/EXTENDED_fits_K15_1_arc_min/obj_4_FIRST_ra012528_8_decm000555_.fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

---

### Batch prediction from a CSV

**Command:** python streamlined_model.py --batch --input_csv ./[PATH_TO_CSV]/[CSV_FILENAME].csv --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

- CSV must contain columns `ra` and `dec` unless specified otherwise:

python streamlined_model.py --batch --input_csv catalog.csv --ra_col RAJ2000 --dec_col DEJ2000


---

### Download cutout only (no prediction)

**Command:** python streamlined_model.py --download --ra [RA_VALUE] --dec [DEC_VALUE] --output outputs/


---

### Re-training the Model

You can retrain the model using your own labeled dataset:

python train_classifier.py --catalog my_training_data.csv --fits_col fits_cutout_path --label_col morphology_first --out_model my_new_model.pt

- Prepare a CSV with at least columns for `fits_cutout_path` (full path to each FITS) and `morphology_first` (class label as COMPACT/EXTENDED/FAINT/FRII).
- All cutouts should be 33×33 pixels.
- The output `.pt` file can then be used with `streamlined_model.py` for prediction.

---

## Results

**Example (test set, GAUSS=ON, best hyperparameters):**

- Test Loss:      0.338
- Test Accuracy:  0.906
- F1-Macro:       0.801
- F1-Weighted:    0.901

| Class     | Precision | Recall | F1-score | Support |
|-----------|-----------|--------|----------|---------|
| COMPACT   | 0.91      | 0.96   | 0.93     | 109     |
| EXTENDED  | 0.70      | 0.62   | 0.66     | 34      |
| FAINT     | 0.98      | 0.99   | 0.98     | 124     |
| FRII      | 0.73      | 0.55   | 0.63     | 20      |

**Best Optuna hyperparameters (from GaussOn_MinLoss_400epochs):**

lr: 0.00110
weight_decay: 0.09863
dropout: 0.11060309102163843
batch: 8
epochs: 550


---

## Troubleshooting:

The script validates downloads: If the server returns HTML or an error, you will see "Server did NOT return a FITS file." and the download will be skipped.

1. **FITS server unreachable:**  
   Ensure you have internet access; FIRST archive sometimes throttles requests. Use appropriate wait times. Sometimes, they also change their website link, so make sure to try downloading a file manually using your browser before running it on the pipeline and update link accordingly.

2. **Gaussian fitting fails or returns NaNs:**  
   Ensure FITS file is 33×33 pixels. Blank or corrupt files will fail.

3. **Model shape mismatch:**  
   The `.pt` checkpoint must match this repo’s model architecture:
   - CNN with layers [16, 32, 64]
   - Gaussian branch (3-element input)
   - Final FC: 1024+16 features
   
4. **Batch stops early:**  
   Errors are printed but the batch process continues.

---

## Citation

If you use this classifier in academic work, please cite:

*Umman Azan, 2025. FIRST Hybrid CNN-Gaussian Quasar Morphology Classifier.*

An arXiv link will be added here once available.

## Contact:
Email: uazan@middlebury.edu & ummanazan@gmail.com

---
