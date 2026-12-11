import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


def test_compute_model_metrics_returns_precision_recall_and_f1():
    """Metrics should reflect the positive-class predictions."""
    y_true = np.array([0, 1, 1, 0])
    predictions = np.array([0, 1, 0, 0])

    precision, recall, f1 = compute_model_metrics(y_true, predictions)

    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(2 / 3)


def test_train_model_and_inference_return_binary_predictions():
    """The trained classifier should predict one binary label per input row."""
    features = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0], [1, 1]],
        dtype=float,
    )
    labels = np.array([0, 0, 1, 1, 0, 1])

    model = train_model(features, labels)
    predictions = inference(model, features)

    assert predictions.shape == labels.shape
    assert set(predictions).issubset({0, 1})


def test_save_and_load_model_preserve_predictions(tmp_path):
    """A serialized model should produce the same predictions after loading."""
    features = np.array([[0], [1], [2], [3]])
    labels = np.array([0, 0, 1, 1])
    model = DummyClassifier(strategy="constant", constant=1)
    model.fit(features, labels)
    model_path = tmp_path / "artifacts" / "model.pkl"

    save_model(model, model_path)
    loaded_model = load_model(model_path)

    np.testing.assert_array_equal(
        inference(model, features),
        inference(loaded_model, features),
    )
