"""
Unit tests for plant disease knowledge base and app logic.
"""

import pytest
from src.disease_info import get_disease_info, DISEASE_KNOWLEDGE_BASE


def test_get_disease_info_known():
    info = get_disease_info("Tomato_Early_Blight")
    assert info["display_name"] == "Tomato Early Blight (Alternaria solani)"
    assert info["category"] == "Fungal Infection"
    assert len(info["visual_indicators"]) > 0
    assert len(info["general_care"]) > 0


def test_get_disease_info_unknown_fallback():
    info = get_disease_info("Unknown_Plant_Disease")
    assert info["category"] == "Unclassified"
    assert "Unknown Plant Disease" in info["display_name"]
    assert len(info["general_care"]) > 0
