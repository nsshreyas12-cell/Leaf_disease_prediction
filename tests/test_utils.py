"""
Unit tests for utility functions and report generators.
"""

import pytest
from src.utils import format_analysis_summary


def test_format_analysis_summary():
    disease_info = {
        "display_name": "Tomato Early Blight",
        "category": "Fungal Infection",
        "severity": "Moderate",
        "overview": "Causes leaf spots with target-like rings.",
        "visual_indicators": ["Dark spots", "Yellow halo"],
        "general_care": ["Prune leaves", "Apply fungicide"],
        "prevention": ["Crop rotation", "Mulching"]
    }
    top_3 = [
        {"class_name": "Tomato_Early_Blight", "probability": 0.87, "info": disease_info},
        {"class_name": "Healthy_Leaf", "probability": 0.10, "info": disease_info},
        {"class_name": "Corn_Common_Rust", "probability": 0.03, "info": disease_info}
    ]
    meta = {
        "original_size": (100, 100),
        "resized_size": (32, 32),
        "input_features": 3072
    }

    summary_text = format_analysis_summary(
        predicted_class="Tomato_Early_Blight",
        confidence=0.87,
        disease_info=disease_info,
        top_predictions=top_3,
        image_meta=meta
    )

    assert isinstance(summary_text, str)
    assert "PLANTCARE AI" in summary_text
    assert "Tomato Early Blight" in summary_text
    assert "87.00%" in summary_text
    assert "Dark spots" in summary_text
    assert "Crop rotation" in summary_text


def test_custom_css_high_contrast_and_tabs():
    from src.utils import CUSTOM_CSS
    assert "div[data-baseweb=\"tab-list\"]" in CUSTOM_CSS
    assert "button[data-baseweb=\"tab\"]" in CUSTOM_CSS
    assert "color: #f8fafc !important;" in CUSTOM_CSS or "color: #f8fafc" in CUSTOM_CSS
    assert "ul[role=\"listbox\"]" in CUSTOM_CSS
    assert "[data-testid=\"stTable\"]" in CUSTOM_CSS

