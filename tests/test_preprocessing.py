"""
Unit tests for image preprocessing module.
"""

import pytest
import numpy as np
from PIL import Image
from src.preprocessing import preprocess_image, validate_image_file


def test_preprocess_image_pil():
    # Create a synthetic 100x100 RGB image
    img = Image.new("RGB", (100, 100), color=(100, 150, 200))
    feature_vec, meta = preprocess_image(img, target_size=(32, 32))

    assert isinstance(feature_vec, np.ndarray)
    assert feature_vec.shape == (3072,)
    assert meta["original_size"] == (100, 100)
    assert meta["resized_size"] == (32, 32)
    assert meta["input_features"] == 3072
    assert meta["min_pixel_val"] >= 0.0
    assert meta["max_pixel_val"] <= 1.0


def test_validate_image_file_invalid():
    valid, msg = validate_image_file("non_existent_file.xyz")
    assert valid is False
    assert "does not exist" in msg or "Unsupported extension" in msg
