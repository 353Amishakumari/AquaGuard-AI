"""Automated test suite for Sentinel-1 SAR ingestion, preprocessing, Otsu, change detection, and U-Net."""

import pytest
import numpy as np
import torch
from pathlib import Path

from src.data_ingestion.sentinel1_loader import Sentinel1Loader, Sentinel1Metadata
from src.preprocessing.sar_preprocessing import SARPreprocessor
from src.models.otsu_detector import OtsuSARDetector
from src.prediction.sar_change_detection import SARChangeDetector
from src.evaluation.segmentation_metrics import compute_segmentation_metrics
from src.models.unet import UNet, BCEDiceLoss


def test_sar_preprocessing_conversions():
    # Linear to dB and back
    linear = np.array([0.01, 0.1, 1.0], dtype=np.float32)
    db = SARPreprocessor.linear_to_db(linear)
    assert np.allclose(db, [-20.0, -10.0, 0.0], atol=1e-3)

    linear_back = SARPreprocessor.db_to_linear(db)
    assert np.allclose(linear, linear_back, atol=1e-3)

    # Filtering
    noisy = np.random.normal(-15.0, 3.0, (50, 50)).astype(np.float32)
    filtered = SARPreprocessor.apply_lee_filter(noisy, window_size=5)
    assert filtered.shape == (50, 50)
    assert np.var(filtered) <= np.var(noisy)

    # Dual-pol ratio in dB
    vv = np.full((10, 10), -12.0, dtype=np.float32)
    vh = np.full((10, 10), -18.0, dtype=np.float32)
    ratio_db = SARPreprocessor.compute_dual_pol_ratio(vv, vh, units="dB")
    assert np.allclose(ratio_db, -6.0)


def test_otsu_water_detector():
    # Bimodal distribution: low mode (water ~ -22 dB) and high mode (land ~ -10 dB)
    np.random.seed(42)
    water = np.random.normal(-22.0, 1.0, 500)
    land = np.random.normal(-10.0, 1.5, 1500)
    sar_sim = np.concatenate([water, land]).reshape(40, 50).astype(np.float32)

    detector = OtsuSARDetector(polarization="VV")
    mask, thresh = detector.detect_water_mask(sar_sim)

    assert mask.shape == (40, 50)
    assert -22.0 < thresh < -10.0
    # Water pixels should be detected accurately
    assert 400 < np.sum(mask) < 600


def test_sar_change_detector():
    dry = np.full((20, 20), -10.0, dtype=np.float32)
    event = np.full((20, 20), -10.0, dtype=np.float32)
    # Simulate flood in bottom-left (backscatter drops from -10 to -20 dB)
    event[10:, :10] = -20.0

    detector = SARChangeDetector(flood_change_threshold_db=-3.0, max_water_level_db=-14.0)
    inundation_mask, delta_db, stats = detector.detect_inundation_mask(event, dry)

    assert inundation_mask.shape == (20, 20)
    assert np.sum(inundation_mask) == 100  # 10x10 flooded patch
    assert stats["inundated_pixel_count"] == 100
    assert np.min(delta_db) <= -10.0


def test_segmentation_metrics():
    # Perfect match
    y_true = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    y_pred = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    m = compute_segmentation_metrics(y_true, y_pred)
    assert m["iou"] == 1.0
    assert m["dice_score"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0

    # Partial match
    y_pred_part = np.array([[1, 1], [0, 1]], dtype=np.uint8)  # 1 false positive
    m_part = compute_segmentation_metrics(y_true, y_pred_part)
    assert m_part["precision"] < 1.0
    assert m_part["recall"] == 1.0
    assert np.isclose(m_part["iou"], 2.0 / 3.0, atol=1e-3)


def test_unet_architecture_forward():
    model = UNet(in_channels=2, out_channels=1, base_features=16)
    dummy_input = torch.randn(2, 2, 64, 64)
    output = model(dummy_input)

    assert output.shape == (2, 1, 64, 64)
    assert (output >= 0.0).all() and (output <= 1.0).all()

    criterion = BCEDiceLoss(alpha=0.5)
    target = torch.randint(0, 2, (2, 1, 64, 64)).float()
    loss = criterion(output, target)
    assert loss.item() >= 0.0
