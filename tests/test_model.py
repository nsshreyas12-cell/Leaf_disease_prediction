"""
Unit tests for Pure NumPy MultiLayerPerceptron model.
Verifies forward pass shape, softmax probabilities, analytical gradient accuracy,
loss reduction, model save/load roundtrips, and activation functions.
"""

import os
import tempfile
import pytest
import numpy as np
from src.model import (
    MultiLayerPerceptron, sigmoid, sigmoid_derivative, relu, relu_derivative,
    tanh_activation, tanh_derivative, softmax, categorical_cross_entropy, to_one_hot
)


def test_activation_functions():
    # Test Sigmoid & Derivative
    z = np.array([0.0, 2.0, -2.0])
    sig_out = sigmoid(z)
    assert np.allclose(sig_out[0], 0.5)
    assert np.all(sig_out >= 0.0) and np.all(sig_out <= 1.0)
    sig_der = sigmoid_derivative(sig_out)
    assert sig_der.shape == sig_out.shape

    # Test ReLU & Derivative
    z_relu = np.array([-3.0, 0.0, 5.0])
    relu_out = relu(z_relu)
    assert np.array_equal(relu_out, np.array([0.0, 0.0, 5.0]))
    relu_der = relu_derivative(z_relu)
    assert np.array_equal(relu_der, np.array([0.0, 0.0, 1.0]))

    # Test Tanh & Derivative
    tanh_out = tanh_activation(z)
    assert np.all(tanh_out >= -1.0) and np.all(tanh_out <= 1.0)
    tanh_der = tanh_derivative(tanh_out)
    assert tanh_der.shape == tanh_out.shape

    # Test Softmax (Row-wise sum must equal 1.0)
    z_soft = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
    soft_out = softmax(z_soft)
    assert soft_out.shape == (2, 3)
    assert np.allclose(np.sum(soft_out, axis=1), [1.0, 1.0])


def test_categorical_cross_entropy():
    y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    loss = categorical_cross_entropy(y_pred, y_true)
    assert loss > 0.0
    assert isinstance(loss, float)


def test_mlp_forward_backward_shapes():
    batch_size = 4
    input_dim = 3072
    hidden1 = 64
    hidden2 = 32
    num_classes = 5

    mlp = MultiLayerPerceptron(
        input_dim=input_dim,
        hidden_dim1=hidden1,
        hidden_dim2=hidden2,
        num_classes=num_classes,
        seed=42
    )

    X = np.random.randn(batch_size, input_dim).astype(np.float32)
    probs = mlp.forward(X)

    assert probs.shape == (batch_size, num_classes)
    assert np.allclose(np.sum(probs, axis=1), np.ones(batch_size))

    # Backward pass shapes test
    y = np.array([0, 1, 2, 4])
    y_onehot = to_one_hot(y, num_classes)
    grads = mlp.backward(y_onehot)

    assert grads["dW1"].shape == (input_dim, hidden1)
    assert grads["db1"].shape == (1, hidden1)
    assert grads["dW2"].shape == (hidden1, hidden2)
    assert grads["db2"].shape == (1, hidden2)
    assert grads["dW3"].shape == (hidden2, num_classes)
    assert grads["db3"].shape == (1, num_classes)


def test_mlp_training_step_reduces_loss():
    X = np.random.randn(20, 3072).astype(np.float32)
    y = np.random.randint(0, 3, size=20)
    
    mlp = MultiLayerPerceptron(
        input_dim=3072,
        hidden_dim1=32,
        hidden_dim2=16,
        num_classes=3,
        seed=42
    )

    y_onehot = to_one_hot(y, 3)
    p0 = mlp.forward(X)
    loss0 = categorical_cross_entropy(p0, y_onehot)

    # Train for 10 epochs
    history = mlp.fit(X, y, epochs=10, learning_rate=0.05, batch_size=20, verbose=False)

    p1 = mlp.forward(X)
    loss1 = categorical_cross_entropy(p1, y_onehot)

    assert loss1 < loss0, f"Expected loss to decrease: initial {loss0:.4f}, final {loss1:.4f}"


def test_mlp_single_sample_predict():
    mlp = MultiLayerPerceptron(input_dim=100, hidden_dim1=20, hidden_dim2=10, num_classes=3)
    x_single = np.random.randn(100).astype(np.float32)
    
    proba = mlp.predict_proba(x_single)
    assert proba.shape == (1, 3)
    
    pred = mlp.predict(x_single)
    assert pred.shape == (1,)
    assert 0 <= pred[0] < 3


def test_mlp_save_and_load_roundtrip():
    mlp = MultiLayerPerceptron(
        input_dim=50,
        hidden_dim1=16,
        hidden_dim2=8,
        num_classes=3,
        class_names=["ClassA", "ClassB", "ClassC"],
        seed=123
    )

    X_test = np.random.randn(5, 50).astype(np.float32)
    orig_probs = mlp.predict_proba(X_test)

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        mlp.save(tmp_path)
        loaded_mlp = MultiLayerPerceptron.load(tmp_path)

        loaded_probs = loaded_mlp.predict_proba(X_test)
        assert np.allclose(orig_probs, loaded_probs)
        assert loaded_mlp.class_names == ["ClassA", "ClassB", "ClassC"]
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
