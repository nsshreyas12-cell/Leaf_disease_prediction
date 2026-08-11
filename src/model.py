"""
Custom Pure-NumPy Multi-Layer Perceptron (MLP) implementation for PlantCare AI.
Includes manual implementations of:
  - Perceptron (z = Wx + b)
  - Activation functions (Sigmoid, ReLU, Tanh, Softmax) & derivatives
  - Categorical Cross-Entropy Loss
  - Analytical Backpropagation & Gradient Descent Optimization
  - Model Serialization & Deserialization
"""

import numpy as np
import joblib
from typing import Dict, List, Tuple, Optional, Any


# ==========================================
# 1. ACTIVATION FUNCTIONS & DERIVATIVES
# ==========================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid activation: 1 / (1 + exp(-z)) with numerical stability clipping."""
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of Sigmoid given activation output a: a * (1 - a)."""
    return a * (1.0 - a)


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, z)."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU given pre-activation z: 1 if z > 0 else 0."""
    return (z > 0).astype(np.float32)


def tanh_activation(z: np.ndarray) -> np.ndarray:
    """Hyperbolic Tangent activation: tanh(z)."""
    return np.tanh(z)


def tanh_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of Tanh given activation output a: 1 - a^2."""
    return 1.0 - np.square(a)


def softmax(z: np.ndarray) -> np.ndarray:
    """
    Numerically stable Softmax activation across columns for input matrix Z of shape (N, C).
    Softmax(z_i) = exp(z_i - max(z)) / sum(exp(z_i - max(z)))
    """
    # Subtract max per row for numerical stability (prevents exp overflow)
    shift_z = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shift_z)
    return exps / np.sum(exps, axis=-1, keepdims=True)


# ==========================================
# 2. LOSS FUNCTIONS
# ==========================================

def categorical_cross_entropy(y_pred: np.ndarray, y_true_onehot: np.ndarray, eps: float = 1e-12) -> float:
    """
    Compute Categorical Cross-Entropy loss.
    L = - (1 / m) * sum( sum( y_true * log(y_pred + eps) ) )
    """
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    m = y_pred.shape[0]
    loss = -np.sum(y_true_onehot * np.log(y_pred_clipped)) / m
    return float(loss)


def to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class labels of shape (m,) into one-hot encoded matrix of shape (m, num_classes)."""
    m = y.shape[0]
    one_hot = np.zeros((m, num_classes), dtype=np.float32)
    one_hot[np.arange(m), y] = 1.0
    return one_hot


# ==========================================
# 3. MULTI-LAYER PERCEPTRON CLASS
# ==========================================

class MultiLayerPerceptron:
    """
    Multi-Layer Perceptron (MLP) built strictly using NumPy.
    Architecture:
        Input Layer  (input_dim)
             ↓
        Dense Layer 1 (hidden_dim1, ReLU)
             ↓
        Dense Layer 2 (hidden_dim2, ReLU)
             ↓
        Output Layer (num_classes, Softmax)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int,
        hidden_dim2: int,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        seed: int = 42
    ):
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.num_classes = num_classes
        self.class_names = class_names if class_names else [f"Class_{i}" for i in range(num_classes)]
        self.seed = seed

        # Weight Initialization (He/Kaiming initialization for ReLU layers)
        np.random.seed(self.seed)
        
        self.W1 = np.random.randn(input_dim, hidden_dim1).astype(np.float32) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim1), dtype=np.float32)

        self.W2 = np.random.randn(hidden_dim1, hidden_dim2).astype(np.float32) * np.sqrt(2.0 / hidden_dim1)
        self.b2 = np.zeros((1, hidden_dim2), dtype=np.float32)

        self.W3 = np.random.randn(hidden_dim2, num_classes).astype(np.float32) * np.sqrt(2.0 / hidden_dim2)
        self.b3 = np.zeros((1, num_classes), dtype=np.float32)

        # Cache for forward values needed in backpropagation
        self._cache: Dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward propagation pass:
            Z1 = X W1 + b1
            A1 = ReLU(Z1)
            Z2 = A1 W2 + b2
            A2 = ReLU(Z2)
            Z3 = A2 W3 + b3
            A3 = Softmax(Z3)
        """
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = relu(Z1)

        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = relu(Z2)

        Z3 = np.dot(A2, self.W3) + self.b3
        A3 = softmax(Z3)

        # Cache values for backprop
        self._cache = {
            "X": X,
            "Z1": Z1, "A1": A1,
            "Z2": Z2, "A2": A2,
            "Z3": Z3, "A3": A3
        }

        return A3

    def backward(self, Y_onehot: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Backward propagation pass to compute analytical gradients.
        
        Outputs gradients: dW1, db1, dW2, db2, dW3, db3
        """
        m = self._cache["X"].shape[0]

        X = self._cache["X"]
        Z1, A1 = self._cache["Z1"], self._cache["A1"]
        Z2, A2 = self._cache["Z2"], self._cache["A2"]
        A3 = self._cache["A3"]

        # Output layer gradient (Softmax + Categorical Cross-Entropy derivative simplifies to A3 - Y)
        dZ3 = (A3 - Y_onehot) / m  # Shape (m, num_classes)
        dW3 = np.dot(A2.T, dZ3)     # Shape (hidden_dim2, num_classes)
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        # Hidden Layer 2 gradient
        dA2 = np.dot(dZ3, self.W3.T)
        dZ2 = dA2 * relu_derivative(Z2)
        dW2 = np.dot(A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Hidden Layer 1 gradient
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "dW1": dW1, "db1": db1,
            "dW2": dW2, "db2": db2,
            "dW3": dW3, "db3": db3
        }

    def update_parameters(self, grads: Dict[str, np.ndarray], learning_rate: float) -> None:
        """Update network weights and biases using Gradient Descent."""
        self.W1 -= learning_rate * grads["dW1"]
        self.b1 -= learning_rate * grads["db1"]
        self.W2 -= learning_rate * grads["dW2"]
        self.b2 -= learning_rate * grads["db2"]
        self.W3 -= learning_rate * grads["dW3"]
        self.b3 -= learning_rate * grads["db3"]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 40,
        learning_rate: float = 0.01,
        batch_size: int = 32,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the MLP model using mini-batch gradient descent.
        Returns training history dict: train_loss, train_acc, val_loss, val_acc.
        """
        num_samples = X_train.shape[0]
        y_train_onehot = to_one_hot(y_train, self.num_classes)

        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }

        for epoch in range(1, epochs + 1):
            # Shuffle training dataset each epoch
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            X_shuffled = X_train[indices]
            y_shuffled_onehot = y_train_onehot[indices]

            # Mini-batch loop
            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled_onehot[start_idx:end_idx]

                # 1. Forward Pass
                self.forward(X_batch)

                # 2. Backward Pass
                grads = self.backward(y_batch)

                # 3. Update Weights
                self.update_parameters(grads, learning_rate)

            # Epoch evaluation
            train_probs = self.forward(X_train)
            train_loss = categorical_cross_entropy(train_probs, y_train_onehot)
            train_preds = np.argmax(train_probs, axis=1)
            train_acc = float(np.mean(train_preds == y_train))

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            if X_val is not None and y_val is not None:
                y_val_onehot = to_one_hot(y_val, self.num_classes)
                val_probs = self.forward(X_val)
                val_loss = categorical_cross_entropy(val_probs, y_val_onehot)
                val_preds = np.argmax(val_probs, axis=1)
                val_acc = float(np.mean(val_preds == y_val))

                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                if verbose and (epoch % 5 == 0 or epoch == 1 or epoch == epochs):
                    print(
                        f"Epoch {epoch:02d}/{epochs:02d} - "
                        f"Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}% | "
                        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%"
                    )
            elif verbose and (epoch % 5 == 0 or epoch == 1 or epoch == epochs):
                print(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}%")

        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns softmax probability distribution over classes for input X."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns argmax predicted class indices for input X."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def save(self, filepath: str) -> None:
        """Save model parameters, architecture config, and class names to file."""
        model_dict = {
            "input_dim": self.input_dim,
            "hidden_dim1": self.hidden_dim1,
            "hidden_dim2": self.hidden_dim2,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "seed": self.seed,
            "weights": {
                "W1": self.W1, "b1": self.b1,
                "W2": self.W2, "b2": self.b2,
                "W3": self.W3, "b3": self.b3
            }
        }
        joblib.dump(model_dict, filepath)
        print(f"Model saved successfully to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "MultiLayerPerceptron":
        """Load trained MLP model instance from saved joblib artifact."""
        model_dict = joblib.load(filepath)
        instance = cls(
            input_dim=model_dict["input_dim"],
            hidden_dim1=model_dict["hidden_dim1"],
            hidden_dim2=model_dict["hidden_dim2"],
            num_classes=model_dict["num_classes"],
            class_names=model_dict["class_names"],
            seed=model_dict["seed"]
        )
        instance.W1 = model_dict["weights"]["W1"]
        instance.b1 = model_dict["weights"]["b1"]
        instance.W2 = model_dict["weights"]["W2"]
        instance.b2 = model_dict["weights"]["b2"]
        instance.W3 = model_dict["weights"]["W3"]
        instance.b3 = model_dict["weights"]["b3"]
        return instance
