#!/usr/bin/env python3
"""
FIRST CLASSIFIER — ALL-IN-ONE PIPELINE
Author: Umman Azan

- Download FIRST FITS cutouts by RA/Dec (single or batch)
- Extract Gaussian shape features (σx, σy, θ)
- Run deep learning classifier (AstroHybrid, use_gauss=True)
- Output results as PNG, CSV, GIF
- Command-line interface for all workflows

Usage examples:
Usage examples:
# Command: python streamlined_model.py --predict --ra [RA_VALUE] --dec [DEC_VALUE] --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --predict --fits_path /[PATH_TO_FOLDER]/[FITS_FILENAME].fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --batch --input_csv /[PATH_TO_CSV]/[CSV_FILENAME].csv --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
# Command: python streamlined_model.py --download --ra [RA_VALUE] --dec [DEC_VALUE] --output outputs/

"""

import os, argparse, requests, logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.modeling import models, fitting
from PIL import Image
import torch
import torch.nn as nn
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from astropy.coordinates import SkyCoord
import astropy.units as u
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")



logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

#############################
# 1. MODEL DEFINITION
#############################
class AstroHybrid(nn.Module):
    """
    CNN + Gaussian features MLP classifier for radio morphology.
    Assumes use_gauss=True.
    """
    def __init__(self, n_classes=4, p_dropout=0.3):
        super().__init__()
        self.use_gauss = True
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.cnn_out = 64 * 4 * 4
        self.mlp = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Dropout(0.1),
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
def fits_to_gif(fits_path, gif_path, cmap="hot"):
    with fits.open(fits_path) as hdul:
        data = hdul[0].data
    data = np.nan_to_num(data)
    vmin, vmax = np.percentile(data, [1, 99])
    norm_data = np.clip((data - vmin) / (vmax - vmin), 0, 1)
    colormap = plt.get_cmap(cmap)
    rgba_img = (colormap(norm_data)[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgba_img)
    img.save(gif_path, format="GIF")

class FITSDownloader:
    """
    Downloads FIRST cutout by RA/Dec. Converts to sexagesimal, gets FITS, makes GIF.
    """
    def __init__(self):
        self.base_url = "https://sundog.stsci.edu/cgi-bin/firstimage"
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64)'})



    def decimal_to_sexagesimal(self, ra_deg, dec_deg):
        coord = SkyCoord(ra=ra_deg*u.deg, dec=dec_deg*u.deg, frame='icrs')
        # The to_string method gives you sexagesimal with explicit formatting control:
        ra_str = coord.ra.to_string(unit=u.hour, sep=' ', pad=True, precision=2)
        dec_str = coord.dec.to_string(unit=u.deg, sep=' ', alwayssign=True, pad=True, precision=2)
        return ra_str, dec_str


    # Image size determines the cutout size in arcminutes (default 1.0 = 33x33 pixels)
    def download_single(self, ra_deg, dec_deg, output_dir, image_size=1.0):
        print(f"[INFO] Starting download for RA={ra_deg}, DEC={dec_deg}")
        os.makedirs(output_dir, exist_ok=True)
        gif_dir = os.path.join(output_dir, "gifs")
        os.makedirs(gif_dir, exist_ok=True)
        ra_str, dec_str = self.decimal_to_sexagesimal(ra_deg, dec_deg)
        ra_clean = ra_str.replace(' ', '').replace('.', '_')[:8]
        dec_clean = dec_str.replace(' ', '').replace('.', '_').replace('+','p').replace('-','m')[:8]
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
            "MaxInt": "10",
            "FITS": "1",         # Request FITS format
            "Download": "1"      # Request direct FITS file
        }

        print(f"[INFO] Requesting FITS from FIRSTIMAGE endpoint...")

        try:
            response = self.session.get(self.base_url, params=params, timeout=180)

            # Validate content — must begin with FITS header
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
        fits_to_gif(fits_path, gif_path)
        print(f"[INFO] Converted FITS to GIF: {gif_path}")
        return fits_path, gif_path

#############################
# 3. GAUSSIAN FEATURE EXTRACTOR
#############################
def gaussian_params(arr):
    arr = np.nan_to_num(arr)
    arr = arr / (arr.max() + 1e-6)
    y, x = np.mgrid[:arr.shape[0], :arr.shape[1]]
    g_init = models.Gaussian2D(amplitude=1, x_mean=16, y_mean=16,
                               x_stddev=5, y_stddev=5, theta=0.0,
                               fixed={'amplitude': True})
    fit = fitting.LevMarLSQFitter()
    g_fit = fit(g_init, x, y, arr)
    return [g_fit.x_stddev.value, g_fit.y_stddev.value, g_fit.theta.value]

LABELS = ['COMPACT', 'EXTENDED', 'FAINT', 'FRII']  # Alphabetical order!

#############################
# 4. PREDICTION LOGIC
#############################
def predict_single(model_path, fits_path, device='cpu'):
    print(f"[INFO] Loading model weights from: {model_path}")
    model = AstroHybrid(n_classes=4, p_dropout=0.3)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"[INFO] Loading FITS data from: {fits_path}")
    with fits.open(fits_path) as hdul:
        arr = hdul[0].data.astype(np.float32)
    arr = np.nan_to_num(arr)
    arr_reshaped = arr.reshape(1, 1, 33, 33)
    gauss = np.array(gaussian_params(arr), dtype=np.float32).reshape(1,3)
    with torch.no_grad():
        img_t = torch.tensor(arr_reshaped, dtype=torch.float32).to(device)
        g_t   = torch.tensor(gauss, dtype=torch.float32).to(device)
        out = model(img_t, g_t)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(probs.argmax())
        pred_label = LABELS[pred_idx]
    print(f"[INFO] Prediction: {pred_label} | Probabilities: {probs}")
    return pred_label, probs

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

def plot_probs_with_cutout(probs, pred_label, ra, dec, fits_path, output_path):
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    import numpy as np
    from astropy.io import fits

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
        ax.text(bar.get_x() + bar.get_width()/2, p + 0.03, f"{p:.3f}", ha='center', va='bottom', fontsize=9, weight='bold')

    # Bold tick labels — this is the warning-free, version-safe way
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
        inset_ax.imshow(cutout, cmap='hot', origin='lower', aspect='auto')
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
def main():
    parser = argparse.ArgumentParser(description="FIRST Classifier Modular CLI")
    parser.add_argument("--predict", action="store_true", help="Predict for a single RA/Dec")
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
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    downloader = FITSDownloader()
    # ----------- DOWNLOAD MODE -----------
    if args.download:
        if args.ra is None or args.dec is None:
            print("ERROR: --download requires --ra and --dec")
            return
        fits_path, gif_path = downloader.download_single(args.ra, args.dec, args.output)
        print(f"Downloaded FITS → {fits_path}")
        print(f"Downloaded GIF  → {gif_path}")
        return
    # ----------- SINGLE PREDICTION -----------
    if args.predict:
        # CASE 1 — user supplies FITS directly
        # Command: python streamlined_model.py --predict --fits_path /[PATH_TO_FOLDER]/[FITS_FILENAME].fits --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
        
        if args.fits_path:
            print(f"[INFO] Using provided FITS file: {args.fits_path}")
            fits_path = args.fits_path
        else:
            # CASE 2 — RA/DEC downloading mode
            # Command: python streamlined_model.py --predict --ra [RA_VALUE] --dec [DEC_VALUE] --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

            if args.ra is None or args.dec is None or args.model is None:
                print("ERROR: --predict requires --ra, --dec, --model (unless --fits_path provided)")
                return
            fits_path, gif_path = downloader.download_single(args.ra, args.dec, args.output)

        # ---- Extract RA/DEC from FITS header ----
        try:
            with fits.open(fits_path) as hdul:
                hdr = hdul[0].header
                ra_actual  = hdr.get("CRVAL1", None)
                dec_actual = hdr.get("CRVAL2", None)
        except Exception as e:
            print(f"[WARN] Could not read CRVAL1/CRVAL2 from FITS header: {e}")
            ra_actual, dec_actual = None, None

        # If FITS header missing RA/DEC → fallback
        if ra_actual is None or dec_actual is None:
            print("[INFO] FITS header missing RA/DEC. Falling back to user-provided values or NA.")
            ra_actual = args.ra if args.ra else "NA"
            dec_actual = args.dec if args.dec else "NA"

        # ---- Run prediction ----
        pred, probs = predict_single(args.model, fits_path)

        # ---- Generate output PNG ----
        safe_ra = str(ra_actual).replace(" ", "_")
        safe_dec = str(dec_actual).replace(" ", "_")
        plot_path = os.path.join(args.output, f"RA{safe_ra}_DEC{safe_dec}_prediction.png")

        plot_probs_with_cutout(
            probs, pred,
            ra_actual, dec_actual,
            fits_path,
            plot_path
        )

        # ---- Write CSV ----
        csv_path = os.path.join(args.output, "predictions.csv")
        row = {"RA": ra_actual, "DEC": dec_actual, "Predicted": pred}
        for c, p in zip(LABELS, probs):
            row[f"Prob_{c}"] = p

        # CSV-writing block
        write_header = not os.path.exists(csv_path)
        pd.DataFrame([row]).to_csv(
            csv_path,
            mode="a",
            index=False,
            header=write_header
)

        print(f"[INFO] Prediction complete")
        print(f"[INFO] Saved PNG → {plot_path}")
        print(f"[INFO] Saved CSV row → {csv_path}")
        return


    # ----------- BATCH MODE -----------
    # Command: python streamlined_model.py --batch --input_csv /[PATH_TO_CSV]/[CSV_FILENAME].csv --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/

    if args.batch:
        if args.input_csv is None or args.model is None:
            print("ERROR: --batch requires --input_csv and --model")
            return

        df = pd.read_csv(args.input_csv)
        results = []

        for i, row in df.iterrows():
            ra, dec = row[args.ra_col], row[args.dec_col]

            try:
                # Download FITS
                fits_path, gif_path = downloader.download_single(ra, dec, args.output)

                # Extract RA/DEC from FITS header
                try:
                    with fits.open(fits_path) as hdul:
                        hdr = hdul[0].header
                        ra_actual  = hdr.get("CRVAL1", None)
                        dec_actual = hdr.get("CRVAL2", None)
                except:
                    ra_actual, dec_actual = None, None

                if ra_actual is None or dec_actual is None:
                    ra_actual  = args.ra if args.ra else "NA"
                    dec_actual = args.dec if args.dec else "NA"

                # Predict
                pred, probs = predict_single(args.model, fits_path)

                # PNG
                safe_ra  = str(ra_actual).replace(" ", "_")
                safe_dec = str(dec_actual).replace(" ", "_")
                plot_path = os.path.join(args.output, f"RA{safe_ra}_DEC{safe_dec}_prediction.png")

                plot_probs_with_cutout(
                    probs, pred,
                    ra_actual, dec_actual,
                    fits_path,
                    plot_path
                )

                # CSV output object
                out = {"RA": ra_actual, "DEC": dec_actual, "Predicted": pred}
                for c, p in zip(LABELS, probs):
                    out[f"Prob_{c}"] = p
                results.append(out)

                print(f"[{i+1}/{len(df)}] {ra_actual}, {dec_actual} → {pred}")

            except Exception as e:
                print(f"[ERROR] Batch row {i} (RA={ra}, DEC={dec}) failed: {e}")

        out_csv = os.path.join(args.output, "predictions.csv")
        pd.DataFrame(results).to_csv(out_csv, index=False)
        print(f"\n[INFO] Batch predictions saved → {out_csv}")
        return

    print("No mode selected. Use --predict, --batch, --download, or --fits_path")

if __name__ == "__main__": 
    main()
    
# Worked: python streamlined_model.py --predict --ra 123.3628833 --dec 10.0734668 --model GaussianOn_MinimumLoss_400epochs.pt --output outputs/
