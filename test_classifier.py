import os
import tempfile
import unittest

import numpy as np
import torch
from astropy.io import fits
from astropy.modeling import models

import evaluate as ev
import streamlined_model as sm
import train_classifier as tc

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(REPO_DIR, "GaussianOn_MinimumLoss_400epochs.pt")

# Softmax outputs of the frozen checkpoint on the four bundled real FIRST cutouts.
# These are reproducibility checks (same weights + same preprocessing -> same numbers),
# not an accuracy claim: the samples are illustrative and may overlap the training set.
EXPECTED_SAMPLE_PROBS = {
    "compact": ("COMPACT", [0.9569518, 0.03236184, 0.00279551, 0.0078908]),
    "extended": ("EXTENDED", [3.8355024e-06, 9.9562019e-01, 2.4161193e-09, 4.3759542e-03]),
    "faint": ("FAINT", [4.11675671e-09, 9.68125707e-04, 9.84600365e-01, 1.44315045e-02]),
    "frii": ("FRII", [1.1525485e-05, 9.1776391e-04, 1.8849116e-03, 9.9718577e-01]),
}


def gaussian_cov(sx, sy, theta):
    """Covariance of an elliptical Gaussian; invariant to the (sx, sy, theta) parameterization ambiguity."""
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.diag([sx ** 2, sy ** 2]) @ rot.T


class TestDefaults(unittest.TestCase):
    def test_defaults_preserve_tuned_numbers(self):
        self.assertEqual(sm.LABELS, ["COMPACT", "EXTENDED", "FAINT", "FRII"])
        self.assertEqual(sm.DEFAULT_CUTOUT_SIZE, 33)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["x_mean"], 16)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["y_mean"], 16)
        self.assertEqual(tc.DEFAULT_BATCH_SIZE, 8)
        self.assertAlmostEqual(tc.DEFAULT_LR, 0.00110)
        self.assertAlmostEqual(tc.DEFAULT_DROPOUT, 0.1106)
        self.assertAlmostEqual(tc.DEFAULT_WEIGHT_DECAY, 0.09863)
        self.assertAlmostEqual(tc.DEFAULT_VAL_SPLIT, 0.15)
        self.assertEqual(tc.DEFAULT_RANDOM_STATE, 42)


class TestPretrainedCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = sm.load_trained_model(CKPT_PATH)

    def test_bundled_real_samples_reproduce_exactly(self):
        for name, (label, expected) in EXPECTED_SAMPLE_PROBS.items():
            with self.subTest(sample=name):
                path = os.path.join(REPO_DIR, "sample_fits", f"sample_{name}.fits")
                pred, probs = sm.predict_single(None, path, model=self.model)
                self.assertEqual(pred, label)
                np.testing.assert_allclose(probs, np.array(expected, dtype=np.float32), rtol=1e-4, atol=1e-7)

    def test_flux_scale_stress_reports_rates(self):
        # Documents a known behavior of the frozen checkpoint: it was trained on raw flux,
        # so its predictions change with absolute brightness (see README, "Known limitations").
        X = np.stack([np.nan_to_num(fits.getdata(os.path.join(REPO_DIR, "sample_fits", f"sample_{n}.fits")))
                      for n in EXPECTED_SAMPLE_PROBS]).astype(np.float32)
        G = np.array([sm.gaussian_params(x) for x in X], dtype=np.float32)
        y = np.array([sm.LABELS.index(lbl) for lbl, _ in EXPECTED_SAMPLE_PROBS.values()])
        out = ev.flux_scale_stress(self.model, X, G, y, scales=(1.0, 10.0))
        self.assertEqual(out["1.0"]["changed_all"], 0.0)
        self.assertGreater(out["10.0"]["changed_all"], 0.0)


class TestFeatures(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:33, :33]
        self.sx, self.sy, self.theta = 4.0, 1.5, 0.3
        self.blob = models.Gaussian2D(1.0, 16, 16, self.sx, self.sy, self.theta)(x, y).astype(np.float32)

    def test_gaussian_fit_recovers_shape(self):
        fitted = sm.gaussian_params(self.blob)
        np.testing.assert_allclose(gaussian_cov(*fitted), gaussian_cov(self.sx, self.sy, self.theta), atol=1e-3)

    def test_gaussian_features_are_flux_scale_invariant(self):
        # The fitter divides by (peak + 1e-6), so invariance holds up to that epsilon at mJy-level peaks.
        np.testing.assert_allclose(sm.gaussian_params(self.blob), sm.gaussian_params(self.blob * 0.003), rtol=1e-3)

    def test_augmentation_keeps_features_consistent(self):
        """Augmented (sigma_x, sigma_y, theta) must describe the augmented image, for every D4 element drawn."""
        g = np.array([self.sx, self.sy, self.theta], dtype=np.float32)
        np.random.seed(0)
        for _ in range(24):
            img_aug, g_aug = tc.AstroDataset._augment_sample(self.blob.copy(), g.copy())
            refit = sm.gaussian_params(img_aug)
            np.testing.assert_allclose(gaussian_cov(*g_aug), gaussian_cov(*refit), atol=1e-3)

    def test_non_33x33_cutout_standardization(self):
        larger = np.pad(self.blob, ((4, 4), (4, 4)), mode="constant")
        self.assertEqual(len(sm.gaussian_params(larger)), 3)
        np.testing.assert_allclose(sm.standardize_cutout_shape(larger, cutout_size=33), self.blob)

    def test_normalization_modes_and_batchnorm_model(self):
        for mode in ["none", "minmax", "zscore", "asinh"]:
            normed = sm.normalize_cutout(self.blob, mode=mode)
            self.assertEqual(normed.shape, (33, 33))
            self.assertFalse(np.isnan(normed).any())
        np.testing.assert_allclose(sm.normalize_cutout(self.blob, "asinh"),
                                   sm.normalize_cutout(self.blob * 50.0, "asinh"), atol=1e-5)
        out = sm.AstroHybrid(n_classes=4, use_batchnorm=True)(torch.randn(2, 1, 33, 33), torch.randn(2, 3))
        self.assertEqual(tuple(out.shape), (2, 4))


class TestFrozenSplits(unittest.TestCase):
    def _write_split(self, d, split, n, n_y=None):
        np.save(os.path.join(d, f"X_{split}.npy"), np.zeros((n, 33, 33), dtype=np.float32))
        np.save(os.path.join(d, f"G_{split}.npy"), np.zeros((n, 3), dtype=np.float32))
        np.save(os.path.join(d, f"y_{split}.npy"), np.zeros(n if n_y is None else n_y, dtype=np.int64))

    def test_load_npy_splits_validates_lengths(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_split(d, "train", 6)
            self._write_split(d, "val", 2)
            self._write_split(d, "test", 2, n_y=3)
            self.assertEqual(len(tc.load_npy_splits(d, include_test=False)["train"][2]), 6)
            with self.assertRaises(ValueError):
                tc.load_npy_splits(d, include_test=True)

    def test_summarize_metrics(self):
        y = np.array([0, 1, 2, 3])
        probs = np.eye(4, dtype=np.float32) * 0.96 + 0.01  # rows sum to 1
        out = ev.summarize(y, probs)
        self.assertEqual(out["accuracy"], 1.0)
        self.assertEqual(out["confusion_matrix"], np.eye(4, dtype=int).tolist())


if __name__ == "__main__":
    unittest.main()
