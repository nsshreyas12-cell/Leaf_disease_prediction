"""
Training Script for PlantCare AI.
Loads dataset from folder, preprocesses leaf images into 3072-dimensional feature vectors,
trains custom pure-NumPy MultiLayerPerceptron model, evaluates metrics,
and saves model weights + evaluation plots.
"""

import os
import sys
import json
import argparse
import numpy as np
from sklearn.model_selection import train_test_split

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import (
    DATA_DIR, MODEL_PATH, METRICS_PATH, OUTPUTS_DIR,
    INPUT_DIM, DEFAULT_HIDDEN_1, DEFAULT_HIDDEN_2,
    DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE,
    DEFAULT_RANDOM_SEED
)
from src.preprocessing import load_dataset_from_folder
from src.model import MultiLayerPerceptron
from src.evaluation import (
    compute_classification_metrics,
    plot_training_curves,
    plot_confusion_matrix
)
from data.sample_generator import generate_sample_dataset


def run_training(
    dataset_dir: str = str(DATA_DIR),
    model_output_path: str = str(MODEL_PATH),
    hidden_dim1: int = DEFAULT_HIDDEN_1,
    hidden_dim2: int = DEFAULT_HIDDEN_2,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_RANDOM_SEED
) -> Tuple[MultiLayerPerceptron, Dict]:
    """Runs complete model training pipeline."""
    print("=" * 65)
    print("[PlantCare AI] - Model Training Pipeline")
    print("=" * 65)

    # Auto-generate sample dataset if dataset folder is empty or missing
    if not os.path.exists(dataset_dir) or not any(os.scandir(dataset_dir)):
        print("Dataset directory empty or missing. Generating initial sample leaf dataset...")
        generate_sample_dataset(output_dir=dataset_dir)

    # 1. Load and Preprocess Dataset
    print(f"Loading and preprocessing leaf images from: {dataset_dir}")
    X, y, class_names = load_dataset_from_folder(dataset_dir)
    print(f"Dataset Loaded Successfully!")
    print(f"  * Total Images:     {X.shape[0]}")
    print(f"  * Input Features:   {X.shape[1]} (32x32x3 flattened)")
    print(f"  * Detected Classes: {len(class_names)} -> {class_names}")

    # 2. Train / Validation Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    print(f"Data Split: {X_train.shape[0]} Training samples | {X_val.shape[0]} Validation samples")

    # 3. Instantiate NumPy MLP Model
    model = MultiLayerPerceptron(
        input_dim=INPUT_DIM,
        hidden_dim1=hidden_dim1,
        hidden_dim2=hidden_dim2,
        num_classes=len(class_names),
        class_names=class_names,
        seed=seed
    )

    print("\nTraining Architecture:")
    print(f"  Input ({INPUT_DIM}) -> Dense ({hidden_dim1}, ReLU) -> Dense ({hidden_dim2}, ReLU) -> Output ({len(class_names)}, Softmax)")
    print(f"  Hyperparameters: lr={learning_rate}, epochs={epochs}, batch_size={batch_size}\n")

    # 4. Train Model via Gradient Descent
    history = model.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        verbose=True
    )

    # 5. Evaluate Validation Performance
    val_preds = model.predict(X_val)
    metrics = compute_classification_metrics(y_val, val_preds, class_names)

    print("\n" + "=" * 65)
    print("FINAL MODEL PERFORMANCE METRICS")
    print("=" * 65)
    print(f"  * Validation Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"  * Weighted Precision:   {metrics['precision_weighted'] * 100:.2f}%")
    print(f"  * Weighted Recall:      {metrics['recall_weighted'] * 100:.2f}%")
    print(f"  * Weighted F1-Score:    {metrics['f1_weighted'] * 100:.2f}%")

    # 6. Save Model Artifact
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    model.save(model_output_path)

    # 7. Save Metrics JSON & Visualizations
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    
    metrics_to_save = {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision_weighted"],
        "recall": metrics["recall_weighted"],
        "f1_score": metrics["f1_weighted"],
        "class_names": class_names,
        "history": history
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"Saved evaluation metrics to: {METRICS_PATH}")

    # Plots
    plot_training_curves(history, save_path=os.path.join(OUTPUTS_DIR, "training_metrics.png"))
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names,
        save_path=os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    )
    print(f"Generated training plots in: {OUTPUTS_DIR}\n")

    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PlantCare AI MLP Model")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size
    )
