#!/usr/bin/env python3
"""
FIRST CLASSIFIER - ALL-IN-ONE PIPELINE
Author: Umman Azan

- Download FIRST FITS cutouts by RA/Dec (single or batch, with optional thread pool concurrency)
- Extract 2D Gaussian shape features (sigma_x, sigma_y, theta) with dynamic centroid initialization
- Run deep learning classifier (AstroHybrid, use_gauss=True)
- Output results as PNG, CSV, GIF
- Command-line interface for all workflows

Usage examples:
# Command: python streamlined_model.py --predict --ra [RA_VALUE] --dec [DEC_VALUE] --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --predict --fits_path /[PATH_TO_FOLDER]/[FITS_FILENAME].fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --batch --input_csv /[PATH_TO_CSV]/[CSV_FILENAME].csv --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --download --ra [RA_VALUE] --dec [DEC_VALUE] --output outputs/
"""

import os
import argparse
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.modeling import models, fitting
from astropy.coordinates import SkyCoord
import astropy.units as u
from PIL import Image
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

#############################
# 0. MODULAR DEFAULTS
#############################
LABELS = ['COMPACT', 'EXTENDED', 'FAINT', 'FRII']  # Alphabetical order!

DEFAULT_CUTOUT_SIZE = 33
DEFAULT_N_CLASSES = 4
DEFAULT_P_DROPOUT = 0.3
DEFAULT_MLP_DROPOUT = 0.1
DEFAULT_GAUSS_INIT = {
    "x_mean": 16,
    "y_mean": 16,
    "x_stddev": 5,
    "y_stddev": 5,
    "theta": 0.0,
}
DEFAULT_FIRST_URL = "https://sundog.stsci.edu/cgi-bin/firstimage"
DEFAULT_IMAGE_SIZE_ARCMIN = 1.0
DEFAULT_MAX_INT = 10
DEFAULT_TIMEOUT = 180
DEFAULT_CMAP = "hot"
DEFAULT_PERCENTILES = (1, 99)


#############################
# 1. MODEL & PREPROCESSING
#############################
def normalize_cutout(arr, mode="none", asinh_softening=0.1):
    """
    Normalize a 2D FITS flux array before passing to the CNN.
    - 'none': raw flux values (default; preserves exact compatibility with GaussianOn_MinimumLoss_400epochs.pt)
    - 'minmax': scale to [0, 1] per cutout
    - 'zscore': zero-mean, unit-variance scaling per cutout
    - 'asinh': inverse hyperbolic sine scaling followed by [0, 1] normalization for high-dynamic-range radio flux
    """
    arr = np.nan_to_num(arr).astype(np.float32)
    if mode is None or mode == "none":
        return arr
    if mode == "minmax":
        vmin, vmax = float(arr.min()), float(arr.max())
        return (arr - vmin) / (vmax - vmin + 1e-6)
    if mode == "zscore":
        return (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
    if mode == "asinh":
        std = float(arr.std()) + 1e-6
        scaled = np.arcsinh(arr / (asinh_softening * std))
        vmin, vmax = float(scaled.min()), float(scaled.max())
        return (scaled - vmin) / (vmax - vmin + 1e-6)
    raise ValueError(f"Unsupported normalize_mode: {mode}. Choose from: none, minmax, zscore, asinh.")


def standardize_cutout_shape(arr, cutout_size=DEFAULT_CUTOUT_SIZE):
    """
    Ensure any 2D FITS cutout matches (cutout_size, cutout_size) via center crop or symmetric zero-padding.
    Leaves already matching (33, 33) arrays untouched.
    """
    arr = np.nan_to_num(arr).astype(np.float32)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    h, w = arr.shape
    if (h, w) == (cutout_size, cutout_size):
        return arr

    out = np.zeros((cutout_size, cutout_size), dtype=np.float32)
    src_y0 = max(0, (h - cutout_size) // 2)
    src_x0 = max(0, (w - cutout_size) // 2)
    dst_y0 = max(0, (cutout_size - h) // 2)
    dst_x0 = max(0, (cutout_size - w) // 2)
    copy_h = min(h, cutout_size)
    copy_w = min(w, cutout_size)
    out[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = arr[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    return out


class AstroHybrid(nn.Module):
    """
    CNN + Gaussian features MLP classifier for radio morphology.
    Assumes use_gauss=True.
    When use_batchnorm=False (default), layer indices and state_dict keys match
    GaussianOn_MinimumLoss_400epochs.pt 100%.
    """
    def __init__(
        self,
        n_classes=DEFAULT_N_CLASSES,
        p_dropout=DEFAULT_P_DROPOUT,
        mlp_dropout=DEFAULT_MLP_DROPOUT,
        cutout_size=DEFAULT_CUTOUT_SIZE,
        use_batchnorm=False,
    ):
        super().__init__()
        self.use_gauss = True
        self.cutout_size = cutout_size
        self.use_batchnorm = use_batchnorm

        if use_batchnorm:
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten()
            )
        else:
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten()
            )

        spatial_dim = cutout_size // 8
        self.cnn_out = 64 * spatial_dim * spatial_dim
        self.mlp = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(16, 16), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(self.cnn_out + 16, 64), nn.ReLU(),
            nn.Dropout(p_dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, img, gauss):
        feat_img = self.cnn(img)
        feat_gauss = self.mlp(gauss)
        fused = torch.cat([feat_img, feat_gauss], dim=1)
        return self.fc(fused)


#############################
# 2. FITS DOWNLOADER
#############################
def fits_to_gif(fits_path, gif_path, cmap=DEFAULT_CMAP, percentiles=DEFAULT_PERCENTILES):
    with fits.open(fits_path) as hdul:
        data = hdul[0].data
    data = np.nan_to_num(data)
    vmin, vmax = np.percentile(data, list(percentiles))
    norm_data = np.clip((data - vmin) / (vmax - vmin + 1e-12), 0, 1)
    colormap = plt.get_cmap(cmap)
    rgba_img = (colormap(norm_data)[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgba_img)
    img.save(gif_path, format="GIF")


class FITSDownloader:
    """
    Downloads FIRST cutout by RA/Dec. Converts to sexagesimal, gets FITS, makes GIF.
    """
    def __init__(self, base_url=DEFAULT_FIRST_URL, timeout=DEFAULT_TIMEOUT, max_int=DEFAULT_MAX_INT, cmap=DEFAULT_CMAP):
        self.base_url = base_url
        self.timeout = timeout
        self.max_int = max_int
        self.cmap = cmap
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64)'})

    def decimal_to_sexagesimal(self, ra_deg, dec_deg):
        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame='icrs')
        ra_str = coord.ra.to_string(unit=u.hour, sep=' ', pad=True, precision=2)
        dec_str = coord.dec.to_string(unit=u.deg, sep=' ', alwayssign=True, pad=True, precision=2)
        return ra_str, dec_str

    # Image size determines the cutout size in arcminutes (default 1.0 = 33x33 pixels)
    def download_single(self, ra_deg, dec_deg, output_dir, image_size=DEFAULT_IMAGE_SIZE_ARCMIN):
        print(f"[INFO] Starting download for RA={ra_deg}, DEC={dec_deg}")
        os.makedirs(output_dir, exist_ok=True)
        gif_dir = os.path.join(output_dir, "gifs")
        os.makedirs(gif_dir, exist_ok=True)
        ra_str, dec_str = self.decimal_to_sexagesimal(ra_deg, dec_deg)
        ra_clean = ra_str.replace(' ', '').replace('.', '_')[:8]
        dec_clean = dec_str.replace(' ', '').replace('.', '_').replace('+', 'p').replace('-', 'm')[:8]
        obj = f"obj_RA{ra_clean}_DEC{dec_clean}"
        fits_path = os.path.join(output_dir, f"{obj}.fits")
        gif_path  = os.path.join(gif_dir,  f"{obj}.gif")
        if os.path.exists(fits_path):
            print(f"[INFO] FITS already exists: {fits_path}")
            return fits_path, gif_path

        # FIRST requires RA and Dec as ONE string with no comma
        full_ra_dec = f"{ra_str}{dec_str}"

        params = {
            "RA": full_ra_dec,
            "Dec": "",
            "Equinox": "J2000",
            "ImageSize": str(image_size),
            "MaxInt": str(self.max_int),
            "FITS": "1",         # Request FITS format
            "Download": "1"      # Request direct FITS file
        }

        print("[INFO] Requesting FITS from FIRSTIMAGE endpoint...")

        try:
            response = self.session.get(self.base_url, params=params, timeout=self.timeout)

            # Validate content - must begin with FITS header
            if not response.content.startswith(b"SIMPLE"):
                print("[ERROR] Server did NOT return a FITS file.")
                print("First 200 bytes:", response.content[:200])
                raise RuntimeError("Received HTML or invalid data instead of FITS.")

        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Exception during HTTP request: {e}")
            print("Possible causes: network restriction, cluster firewall, or FIRST server downtime.")
            print("Try: run the script on a different network, VPN, or download FITS manually and place them in your output folder.")
            raise

        with open(fits_path, 'wb') as f:
            f.write(response.content)
        print(f"[INFO] Downloaded FITS to: {fits_path}")
        fits_to_gif(fits_path, gif_path, cmap=self.cmap)
        print(f"[INFO] Converted FITS to GIF: {gif_path}")
        return fits_path, gif_path

    def download_batch_parallel(self, coords, output_dir, image_size=DEFAULT_IMAGE_SIZE_ARCMIN, max_workers=4):
        """
        Download multiple (ra_deg, dec_deg) targets concurrently using a thread pool.
        Returns a list of (fits_path, gif_path, error) in the same order as coords.
        """
        def _worker(ra_dec):
            ra, dec = ra_dec
            try:
                f_path, g_path = self.download_single(ra, dec, output_dir, image_size=image_size)
                return f_path, g_path, None
            except Exception as exc:
                return None, None, exc

        if max_workers <= 1:
            return [_worker(c) for c in coords]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(_worker, coords))


#############################
# 3. GAUSSIAN FEATURE EXTRACTOR
#############################
def gaussian_params(
    arr,
    x_mean=None,
    y_mean=None,
    x_stddev=DEFAULT_GAUSS_INIT["x_stddev"],
    y_stddev=DEFAULT_GAUSS_INIT["y_stddev"],
    theta=DEFAULT_GAUSS_INIT["theta"],
):
    """
    Fit a 2D Gaussian to the cutout and return [sigma_x, sigma_y, theta].
    Defaults to (x_mean=16, y_mean=16) for 33x33 cutouts, or dynamically centers at
    (width // 2, height // 2) for non-33x33 cutouts when x_mean/y_mean are not specified.
    """
    arr = np.nan_to_num(arr)
    arr = arr / (arr.max() + 1e-6)
    h, w = arr.shape[:2]
    if x_mean is None:
        x_mean = DEFAULT_GAUSS_INIT["x_mean"] if w == DEFAULT_CUTOUT_SIZE else (w // 2)
    if y_mean is None:
        y_mean = DEFAULT_GAUSS_INIT["y_mean"] if h == DEFAULT_CUTOUT_SIZE else (h // 2)

    y, x = np.mgrid[:h, :w]
    g_init = models.Gaussian2D(
        amplitude=1,
        x_mean=x_mean,
        y_mean=y_mean,
        x_stddev=x_stddev,
        y_stddev=y_stddev,
        theta=theta,
        fixed={'amplitude': True},
    )
    fit = fitting.LevMarLSQFitter()
    g_fit = fit(g_init, x, y, arr)
    return [float(g_fit.x_stddev.value), float(g_fit.y_stddev.value), float(g_fit.theta.value)]


#############################
# 4. PREDICTION LOGIC
#############################
def load_trained_model(
    model_path,
    device='cpu',
    n_classes=DEFAULT_N_CLASSES,
    p_dropout=DEFAULT_P_DROPOUT,
    cutout_size=DEFAULT_CUTOUT_SIZE,
    use_batchnorm=False,
):
    print(f"[INFO] Loading model weights from: {model_path}")
    state = torch.load(model_path, map_location=device)
    # Auto-detect whether checkpoint contains BatchNorm2d running_mean keys if not explicitly forced
    has_bn_keys = any("running_mean" in k for k in state.keys())
    model = AstroHybrid(
        n_classes=n_classes,
        p_dropout=p_dropout,
        cutout_size=cutout_size,
        use_batchnorm=(use_batchnorm or has_bn_keys),
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_single(
    model_path,
    fits_path,
    device='cpu',
    cutout_size=DEFAULT_CUTOUT_SIZE,
    p_dropout=DEFAULT_P_DROPOUT,
    normalize_mode="none",
    use_batchnorm=False,
    gauss_kwargs=None,
    model=None,
):
    if model is None:
        model = load_trained_model(
            model_path,
            device=device,
            n_classes=len(LABELS),
            p_dropout=p_dropout,
            cutout_size=cutout_size,
            use_batchnorm=use_batchnorm,
        )
    print(f"[INFO] Loading FITS data from: {fits_path}")
    with fits.open(fits_path) as hdul:
        arr = hdul[0].data.astype(np.float32)
    arr = standardize_cutout_shape(arr, cutout_size=cutout_size)
    g_params = gaussian_params(arr, **(gauss_kwargs or {}))
    arr_norm = normalize_cutout(arr, mode=normalize_mode)
    arr_reshaped = arr_norm.reshape(1, 1, cutout_size, cutout_size)
    gauss = np.array(g_params, dtype=np.float32).reshape(1, 3)
    with torch.no_grad():
        img_t = torch.tensor(arr_reshaped, dtype=torch.float32).to(device)
        g_t   = torch.tensor(gauss, dtype=torch.float32).to(device)
        out = model(img_t, g_t)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        pred_label = LABELS[pred_idx]
    print(f"[INFO] Prediction: {pred_label} | Probabilities: {probs}")
    return pred_label, probs


def extract_ra_dec_from_fits(fits_path, fallback_ra=None, fallback_dec=None):
    ra_actual, dec_actual = None, None
    try:
        with fits.open(fits_path) as hdul:
            hdr = hdul[0].header
            ra_actual  = hdr.get("CRVAL1", None)
            dec_actual = hdr.get("CRVAL2", None)
    except Exception as e:
        print(f"[WARN] Could not read CRVAL1/CRVAL2 from FITS header: {e}")

    if ra_actual is None or dec_actual is None:
        print("[INFO] FITS header missing RA/DEC. Falling back to user-provided values or NA.")
        ra_actual = fallback_ra if fallback_ra is not None else "NA"
        dec_actual = fallback_dec if fallback_dec is not None else "NA"
    return ra_actual, dec_actual


def plot_probs_with_cutout(probs, pred_label, ra, dec, fits_path, output_path, cmap=DEFAULT_CMAP):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12
    })

    try:
        ra_fmt = f"{float(ra):.3f}"
        dec_fmt = f"{float(dec):.3f}"
    except Exception:
        ra_fmt = ra
        dec_fmt = dec

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(LABELS, probs, color='#4977db', alpha=0.85, label="Class Probabilities")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability", weight='bold')
    ax.set_title(f"RA={ra_fmt}, DEC={dec_fmt}", pad=10, weight='bold', loc='left')

    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.03, f"{p:.3f}", ha='center', va='bottom', fontsize=9, weight='bold')

    # Bold tick labels - warning-free, version-safe way
    for tick in ax.xaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight('bold')

    ax.legend(loc="upper left", fontsize=11, frameon=False)

    try:
        with fits.open(fits_path) as hdul:
            cutout = hdul[0].data
        cutout = np.nan_to_num(cutout)
        bbox = ax.get_position()
        inset_width = 0.2
        inset_height = 0.3
        x0 = bbox.x1 - 0.11  # - brings closer!
        y0 = bbox.y0 + (bbox.height - inset_height) / 2

        inset_ax = fig.add_axes([x0, y0, inset_width, inset_height])
        inset_ax.imshow(cutout, cmap=cmap, origin='lower', aspect='auto')
        inset_ax.axis('off')
        inset_ax.text(
            0.5, -0.12, f"Prediction: {pred_label}",
            fontsize=8, fontweight='semibold', ha='center', va='top', transform=inset_ax.transAxes
        )
    except Exception as e:
        print(f"Could not overlay FITS image: {e}")

    fig.subplots_adjust(left=0.11, right=0.78, top=0.91, bottom=0.14)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    plt.rcdefaults()


#############################
# 5. MAIN CLI
#############################
def build_arg_parser():
    parser = argparse.ArgumentParser(description="FIRST Classifier Modular CLI")
    parser.add_argument("--predict", action="store_true", help="Predict for a single RA/Dec or local FITS")
    parser.add_argument("--batch", action="store_true", help="Predict for a full CSV")
    parser.add_argument("--download", action="store_true", help="Download cutout only")
    parser.add_argument("--ra",  type=float, help="Right Ascension (degrees, J2000)")
    parser.add_argument("--dec", type=float, help="Declination (degrees, J2000)")
    parser.add_argument("--fits_path", type=str, help="Path to a local FITS file (overrides --ra/--dec download)")
    parser.add_argument("--model", type=str, help="Path to .pt checkpoint")
    parser.add_argument("--input_csv", type=str, help="Input CSV file (for batch mode)")
    parser.add_argument("--ra_col",  type=str, default="ra", help="RA column name in CSV")
    parser.add_argument("--dec_col", type=str, default="dec", help="Dec column name in CSV")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    # Modular configuration overrides (preserving original defaults)
    parser.add_argument("--device", type=str, default="cpu", help="Inference device (default: cpu)")
    parser.add_argument("--cutout_size", type=int, default=DEFAULT_CUTOUT_SIZE, help="FITS cutout pixel dimension (default: 33)")
    parser.add_argument("--image_size", type=float, default=DEFAULT_IMAGE_SIZE_ARCMIN, help="FIRST cutout size in arcminutes (default: 1.0)")
    parser.add_argument("--p_dropout", type=float, default=DEFAULT_P_DROPOUT, help="Classifier head dropout probability (default: 0.3)")
    parser.add_argument("--normalize", type=str, default="none", choices=["none", "minmax", "zscore", "asinh"], help="Cutout flux normalization mode (default: none for pretrained checkpoint compatibility)")
    parser.add_argument("--batchnorm", action="store_true", help="Enable BatchNorm2d layers in CNN (auto-detected from checkpoint)")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel download workers in batch mode (default: 1)")
    parser.add_argument("--x_mean", type=float, default=None, help="Initial 2D Gaussian x_mean (default: 16 for 33x33, else width//2)")
    parser.add_argument("--y_mean", type=float, default=None, help="Initial 2D Gaussian y_mean (default: 16 for 33x33, else height//2)")
    parser.add_argument("--x_stddev", type=float, default=DEFAULT_GAUSS_INIT["x_stddev"], help="Initial 2D Gaussian x_stddev (default: 5)")
    parser.add_argument("--y_stddev", type=float, default=DEFAULT_GAUSS_INIT["y_stddev"], help="Initial 2D Gaussian y_stddev (default: 5)")
    parser.add_argument("--theta", type=float, default=DEFAULT_GAUSS_INIT["theta"], help="Initial 2D Gaussian rotation angle theta (default: 0.0)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP request timeout in seconds (default: 180)")
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP, help="Colormap for GIF and inset cutout (default: hot)")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    downloader = FITSDownloader(timeout=args.timeout, cmap=args.cmap)
    gauss_kwargs = {
        "x_mean": args.x_mean,
        "y_mean": args.y_mean,
        "x_stddev": args.x_stddev,
        "y_stddev": args.y_stddev,
        "theta": args.theta,
    }

    # ----------- DOWNLOAD MODE -----------
    if args.download:
        if args.ra is None or args.dec is None:
            print("ERROR: --download requires --ra and --dec")
            return
        fits_path, gif_path = downloader.download_single(args.ra, args.dec, args.output, image_size=args.image_size)
        print(f"Downloaded FITS -> {fits_path}")
        print(f"Downloaded GIF  -> {gif_path}")
        return

    # ----------- SINGLE PREDICTION -----------
    if args.predict:
        # CASE 1 - user supplies FITS directly
        # Command: python streamlined_model.py --predict --fits_path /[PATH_TO_FOLDER]/[FITS_FILENAME].fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
        if args.fits_path:
            if args.model is None:
                print("ERROR: --predict with --fits_path requires --model")
                return
            print(f"[INFO] Using provided FITS file: {args.fits_path}")
            fits_path = args.fits_path
        else:
            # CASE 2 - RA/DEC downloading mode
            # Command: python streamlined_model.py --predict --ra [RA_VALUE] --dec [DEC_VALUE] --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
            if args.ra is None or args.dec is None or args.model is None:
                print("ERROR: --predict requires --ra, --dec, --model (unless --fits_path provided)")
                return
            fits_path, gif_path = downloader.download_single(args.ra, args.dec, args.output, image_size=args.image_size)

        ra_actual, dec_actual = extract_ra_dec_from_fits(fits_path, fallback_ra=args.ra, fallback_dec=args.dec)

        # ---- Run prediction ----
        pred, probs = predict_single(
            args.model,
            fits_path,
            device=args.device,
            cutout_size=args.cutout_size,
            p_dropout=args.p_dropout,
            normalize_mode=args.normalize,
            use_batchnorm=args.batchnorm,
            gauss_kwargs=gauss_kwargs,
        )

        # ---- Generate output PNG ----
        safe_ra = str(ra_actual).replace(" ", "_")
        safe_dec = str(dec_actual).replace(" ", "_")
        plot_path = os.path.join(args.output, f"RA{safe_ra}_DEC{safe_dec}_prediction.png")

        plot_probs_with_cutout(
            probs, pred,
            ra_actual, dec_actual,
            fits_path,
            plot_path,
            cmap=args.cmap,
        )

        # ---- Write CSV ----
        csv_path = os.path.join(args.output, "predictions.csv")
        row = {"RA": ra_actual, "DEC": dec_actual, "Predicted": pred}
        for c, p in zip(LABELS, probs):
            row[f"Prob_{c}"] = p

        write_header = not os.path.exists(csv_path)
        pd.DataFrame([row]).to_csv(
            csv_path,
            mode="a",
            index=False,
            header=write_header
        )

        print("[INFO] Prediction complete")
        print(f"[INFO] Saved PNG -> {plot_path}")
        print(f"[INFO] Saved CSV row -> {csv_path}")
        return

    # ----------- BATCH MODE -----------
    # Command: python streamlined_model.py --batch --input_csv /[PATH_TO_CSV]/[CSV_FILENAME].csv --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
    if args.batch:
        if args.input_csv is None or args.model is None:
            print("ERROR: --batch requires --input_csv and --model")
            return

        df = pd.read_csv(args.input_csv)
        results = []
        loaded_model = load_trained_model(
            args.model,
            device=args.device,
            n_classes=len(LABELS),
            p_dropout=args.p_dropout,
            cutout_size=args.cutout_size,
            use_batchnorm=args.batchnorm,
        )

        coords = [(row[args.ra_col], row[args.dec_col]) for _, row in df.iterrows()]
        downloads = downloader.download_batch_parallel(
            coords, args.output, image_size=args.image_size, max_workers=args.workers
        )

        for i, ((ra, dec), (fits_path, gif_path, dl_err)) in enumerate(zip(coords, downloads)):
            if dl_err is not None or fits_path is None:
                print(f"[ERROR] Batch row {i} (RA={ra}, DEC={dec}) failed during download: {dl_err}")
                continue

            try:
                # Extract RA/DEC from FITS header (fallback to current row RA/Dec)
                ra_actual, dec_actual = extract_ra_dec_from_fits(fits_path, fallback_ra=ra, fallback_dec=dec)

                # Predict
                pred, probs = predict_single(
                    args.model,
                    fits_path,
                    device=args.device,
                    cutout_size=args.cutout_size,
                    p_dropout=args.p_dropout,
                    normalize_mode=args.normalize,
                    use_batchnorm=args.batchnorm,
                    gauss_kwargs=gauss_kwargs,
                    model=loaded_model,
                )

                # PNG
                safe_ra  = str(ra_actual).replace(" ", "_")
                safe_dec = str(dec_actual).replace(" ", "_")
                plot_path = os.path.join(args.output, f"RA{safe_ra}_DEC{safe_dec}_prediction.png")

                plot_probs_with_cutout(
                    probs, pred,
                    ra_actual, dec_actual,
                    fits_path,
                    plot_path,
                    cmap=args.cmap,
                )

                # CSV output object
                out = {"RA": ra_actual, "DEC": dec_actual, "Predicted": pred}
                for c, p in zip(LABELS, probs):
                    out[f"Prob_{c}"] = p
                results.append(out)

                print(f"[{i+1}/{len(df)}] {ra_actual}, {dec_actual} -> {pred}")

            except Exception as e:
                print(f"[ERROR] Batch row {i} (RA={ra}, DEC={dec}) failed: {e}")

        out_csv = os.path.join(args.output, "predictions.csv")
        pd.DataFrame(results).to_csv(out_csv, index=False)
        print(f"\n[INFO] Batch predictions saved -> {out_csv}")
        return

    print("No mode selected. Use --predict, --batch, --download, or --fits_path")


if __name__ == "__main__":
    main()

# Worked: python streamlined_model.py --predict --ra 123.3628833 --dec 10.0734668 --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
