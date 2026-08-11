"""
Evaluation metrics and plotting utilities for PlantCare AI.
Calculates Accuracy, Precision, Recall, F1-Score, Confusion Matrix,
and generates publication-quality Matplotlib visual figures.
"""

import os
import json
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """
    Computes overall and per-class metrics: Accuracy, Precision, Recall, F1-Score.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))

    # Per class breakdown
    per_class_prec, per_class_rec, per_class_f1, per_class_supp = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), average=None, zero_division=0
    )

    per_class_metrics = {}
    for idx, cname in enumerate(class_names):
        per_class_metrics[cname] = {
            "precision": float(per_class_prec[idx]),
            "recall": float(per_class_rec[idx]),
            "f1_score": float(per_class_f1[idx]),
            "support": int(per_class_supp[idx])
        }

    return {
        "accuracy": acc,
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "f1_weighted": float(f1),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_metrics
    }


def plot_training_curves(history: Dict[str, List[float]], save_path: Optional[str] = None) -> plt.Figure:
    """
    Plots training & validation loss and accuracy over epochs.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=100)
    fig.patch.set_facecolor('#0f172a')
    
    epochs = range(1, len(history["train_loss"]) + 1)

    # Style axes
    for ax in (ax1, ax2):
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        ax.grid(True, linestyle='--', alpha=0.3, color='#475569')

    # Loss Plot
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#10b981", linewidth=2)
    if "val_loss" in history and history["val_loss"]:
        ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#f59e0b", linewidth=2, linestyle="--")
    ax1.set_title("Cross-Entropy Loss Trend", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='white')

    # Accuracy Plot
    train_acc_pct = [a * 100 for a in history["train_acc"]]
    ax2.plot(epochs, train_acc_pct, label="Train Acc (%)", color="#3b82f6", linewidth=2)
    if "val_acc" in history and history["val_acc"]:
        val_acc_pct = [a * 100 for a in history["val_acc"]]
        ax2.plot(epochs, val_acc_pct, label="Val Acc (%)", color="#ec4899", linewidth=2, linestyle="--")
    ax2.set_title("Classification Accuracy Trend", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='white')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')

    return fig


def plot_confusion_matrix(
    cm_matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Renders a formatted confusion matrix heatmap.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=100)
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    # Clean display labels
    clean_labels = [c.replace("_", " ") for c in class_names]

    im = ax.imshow(cm_matrix, interpolation='nearest', cmap=plt.cm.Greens)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax, 'yticklabels'), color='white')

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(clean_labels, rotation=45, ha="right", color="white", fontsize=9)
    ax.set_yticklabels(clean_labels, color="white", fontsize=9)

    ax.set_title("Confusion Matrix", fontsize=12, fontweight="bold", color="white", pad=12)
    ax.set_ylabel("True Label", color="white", fontweight="bold")
    ax.set_xlabel("Predicted Label", color="white", fontweight="bold")

    # Annotate numbers in matrix cells
    thresh = cm_matrix.max() / 2.0 if cm_matrix.max() > 0 else 1.0
    for i in range(cm_matrix.shape[0]):
        for j in range(cm_matrix.shape[1]):
            val = cm_matrix[i, j]
            color = "white" if val < thresh else "#0f172a"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_color('#334155')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')

    return fig
