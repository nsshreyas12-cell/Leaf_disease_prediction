"""
Image preprocessing and validation pipeline for PlantCare AI.
Handles image format verification, RGB conversion, resizing, pixel normalization,
and feature vector generation (32x32x3 = 3072 features).
"""

import os
from typing import Tuple, Dict, Any, Union, List
import numpy as np
from PIL import Image

from config import IMAGE_SIZE, IMAGE_CHANNELS, INPUT_DIM, ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB


def validate_image_file(file_or_path: Union[str, bytes, Any]) -> Tuple[bool, str]:
    """
    Validate that an uploaded file or path is a safe, uncorrupted, supported leaf image.
    
    Returns:
        (is_valid, error_message)
    """
    try:
        if isinstance(file_or_path, str):
            if not os.path.exists(file_or_path):
                return False, f"File path does not exist: {file_or_path}"
            ext = os.path.splitext(file_or_path)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                return False, f"Unsupported extension {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            size_mb = os.path.getsize(file_or_path) / (1024 * 1024)
            if size_mb > MAX_FILE_SIZE_MB:
                return False, f"File size ({size_mb:.1f}MB) exceeds limit of {MAX_FILE_SIZE_MB}MB."
            img = Image.open(file_or_path)
            img.verify()
        else:
            # Bytes or Streamlit UploadedFile
            file_or_path.seek(0, os.SEEK_END)
            size_mb = file_or_path.tell() / (1024 * 1024)
            file_or_path.seek(0)
            if size_mb > MAX_FILE_SIZE_MB:
                return False, f"File size ({size_mb:.1f}MB) exceeds maximum limit of {MAX_FILE_SIZE_MB}MB."
            img = Image.open(file_or_path)
            img.verify()
            file_or_path.seek(0)  # Reset stream after verify
            
        return True, ""
    except Exception as e:
        return False, f"Invalid or corrupted image file: {str(e)}"


def preprocess_image(
    image_input: Union[str, Image.Image, Any],
    target_size: Tuple[int, int] = IMAGE_SIZE
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Preprocesses a single image for the MLP model:
      1. Open / extract Image object
      2. Convert to RGB mode
      3. Capture original metadata (dimensions, mode)
      4. Resize to target size (default 32x32) using bilinear interpolation
      5. Convert to NumPy array and normalize to range [0.0, 1.0]
      6. Flatten to 1D feature vector of dimension target_size[0] * target_size[1] * 3
      
    Returns:
        (feature_vector, metadata_dict)
    """
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        # Streamlit UploadedFile or BytesIO
        img = Image.open(image_input)

    orig_width, orig_height = img.size
    orig_mode = img.mode

    # Convert to RGB (handles RGBA, Grayscale, Palette images cleanly)
    img_rgb = img.convert("RGB")

    # Resize to target input dimensions (32x32)
    img_resized = img_rgb.resize(target_size, Image.Resampling.BILINEAR)

    # Convert to NumPy array float32 and normalize [0, 1]
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0

    # Flatten to 1D vector (3072 features)
    feature_vector = img_array.flatten()

    metadata = {
        "original_size": (orig_width, orig_height),
        "original_mode": orig_mode,
        "resized_size": target_size,
        "input_features": len(feature_vector),
        "min_pixel_val": float(feature_vector.min()),
        "max_pixel_val": float(feature_vector.max()),
        "pil_image": img_rgb
    }

    return feature_vector, metadata


def load_dataset_from_folder(
    dataset_dir: str,
    target_size: Tuple[int, int] = IMAGE_SIZE
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Scans a folder structured as:
        dataset_dir/
            Class_A/
                img1.jpg
            Class_B/
                img2.png
                
    Returns:
        X: np.ndarray of shape (N, feature_dim)
        y: np.ndarray of shape (N,) integer class indices
        class_names: List[str] sorted list of class folder names
    """
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    # Discover directories
    class_names = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith(".")
    ])

    if not class_names:
        raise ValueError(f"No subdirectories (classes) found in dataset directory: {dataset_dir}")

    X_list = []
    y_list = []

    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(dataset_dir, class_name)
        for root, _, files in os.walk(class_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in ALLOWED_EXTENSIONS:
                    file_path = os.path.join(root, file)
                    try:
                        feature_vec, _ = preprocess_image(file_path, target_size=target_size)
                        X_list.append(feature_vec)
                        y_list.append(class_idx)
                    except Exception as e:
                        print(f"Skipping unreadable file {file_path}: {e}")

    if not X_list:
        raise ValueError(f"No valid images found across classes in {dataset_dir}")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    return X, y, class_names
