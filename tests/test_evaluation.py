"""
Unit tests for evaluation metrics and plot generation.
"""

import os
import tempfile
import pytest
import numpy as np
import matplotlib.pyplot as plt
from src.evaluation import compute_classification_metrics, plot_training_curves, plot_confusion_matrix


def test_compute_classification_metrics():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 1])
    class_names = ["Healthy", "Blight", "Rust"]

    metrics = compute_classification_metrics(y_true, y_pred, class_names)

    assert "accuracy" in metrics
    assert "precision_weighted" in metrics
    assert "recall_weighted" in metrics
    assert "f1_weighted" in metrics
    assert "confusion_matrix" in metrics
    assert "per_class" in metrics

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_plot_training_curves():
    history = {
        "train_loss": [1.5, 1.2, 0.8, 0.5],
        "train_acc": [0.3, 0.5, 0.7, 0.9],
        "val_loss": [1.6, 1.3, 0.9, 0.6],
        "val_acc": [0.25, 0.45, 0.65, 0.85]
    }

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        fig = plot_training_curves(history, save_path=tmp_path)
        assert isinstance(fig, plt.Figure)
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 0
    finally:
        plt.close("all")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_plot_confusion_matrix():
    cm = np.array([[10, 2], [1, 12]])
    class_names = ["ClassA", "ClassB"]

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        fig = plot_confusion_matrix(cm, class_names, save_path=tmp_path)
        assert isinstance(fig, plt.Figure)
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 0
    finally:
        plt.close("all")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
