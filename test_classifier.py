import os
import tempfile
import unittest
import numpy as np
import torch
from astropy.io import fits

import streamlined_model as sm
import train_classifier as tc


class TestClassifierModularCleanup(unittest.TestCase):
    def setUp(self):
        self.repo_dir = os.path.dirname(os.path.abspath(__file__))
        self.ckpt_path = os.path.join(self.repo_dir, "GaussianOn_MinimumLoss_400epochs.pt")
        np.random.seed(42)
        y, x = np.mgrid[:33, :33]
        self.synthetic_cutout = (
            np.exp(-((x - 16) ** 2 / (2 * 3.5 ** 2) + (y - 16) ** 2 / (2 * 2.2 ** 2)))
            + 0.02 * np.random.randn(33, 33)
        ).astype(np.float32)

    def test_defaults_preserve_exact_tuned_numbers(self):
        self.assertEqual(sm.LABELS, ['COMPACT', 'EXTENDED', 'FAINT', 'FRII'])
        self.assertEqual(sm.DEFAULT_CUTOUT_SIZE, 33)
        self.assertAlmostEqual(sm.DEFAULT_P_DROPOUT, 0.3)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["x_mean"], 16)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["y_mean"], 16)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["x_stddev"], 5)
        self.assertEqual(sm.DEFAULT_GAUSS_INIT["y_stddev"], 5)
        self.assertAlmostEqual(sm.DEFAULT_GAUSS_INIT["theta"], 0.0)
        self.assertEqual(tc.DEFAULT_EPOCHS, 500)
        self.assertEqual(tc.DEFAULT_BATCH_SIZE, 8)
        self.assertAlmostEqual(tc.DEFAULT_LR, 0.00110)
        self.assertAlmostEqual(tc.DEFAULT_DROPOUT, 0.1106)
        self.assertAlmostEqual(tc.DEFAULT_WEIGHT_DECAY, 0.09863)
        self.assertAlmostEqual(tc.DEFAULT_VAL_SPLIT, 0.15)
        self.assertEqual(tc.DEFAULT_RANDOM_STATE, 42)

    def test_pretrained_checkpoint_bit_identical_inference(self):
        with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
            fits_path = tmp.name
        try:
            fits.PrimaryHDU(self.synthetic_cutout).writeto(fits_path, overwrite=True)
            pred, probs = sm.predict_single(self.ckpt_path, fits_path)
            self.assertEqual(pred, "FRII")
            expected = np.array([2.0392026e-06, 4.7489092e-02, 1.6514339e-02, 9.3599457e-01], dtype=np.float32)
            np.testing.assert_allclose(probs, expected, rtol=1e-5, atol=1e-6)
        finally:
            if os.path.exists(fits_path):
                os.remove(fits_path)

    def test_non_33x33_cutout_standardization_and_dynamic_gaussian(self):
        larger = np.pad(self.synthetic_cutout, ((4, 4), (4, 4)), mode="constant")
        self.assertEqual(larger.shape, (41, 41))
        g_41 = sm.gaussian_params(larger)
        self.assertEqual(len(g_41), 3)
        standardized = sm.standardize_cutout_shape(larger, cutout_size=33)
        self.assertEqual(standardized.shape, (33, 33))
        np.testing.assert_allclose(standardized, self.synthetic_cutout)

    def test_normalization_and_batchnorm_and_augmentation(self):
        for mode in ["none", "minmax", "zscore", "asinh"]:
            normed = sm.normalize_cutout(self.synthetic_cutout, mode=mode)
            self.assertEqual(normed.shape, (33, 33))
            self.assertFalse(np.isnan(normed).any())

        model_bn = sm.AstroHybrid(n_classes=4, p_dropout=0.1106, use_batchnorm=True)
        x_t = torch.randn(2, 1, 33, 33)
        g_t = torch.randn(2, 3)
        out = model_bn(x_t, g_t)
        self.assertEqual(out.shape, (2, 4))

        ds = tc.AstroDataset(
            np.stack([self.synthetic_cutout, self.synthetic_cutout]),
            np.array([[3.5, 2.2, 0.4], [3.5, 2.2, 0.4]], dtype=np.float32),
            np.array([0, 3]),
            augment=True,
            normalize_mode="asinh",
        )
        img_t, gauss_t, label_t = ds[0]
        self.assertEqual(tuple(img_t.shape), (1, 33, 33))
        self.assertEqual(tuple(gauss_t.shape), (3,))


if __name__ == "__main__":
    unittest.main()
