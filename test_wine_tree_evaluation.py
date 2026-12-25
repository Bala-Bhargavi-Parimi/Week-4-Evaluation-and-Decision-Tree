import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from wine_tree_evaluation import compute_regression_metrics, run_depth_experiment


def test_regression_metrics_exact_workshop_values():
    true_vals = [12.0, 18.0, 24.0, 30.0]
    est_vals = [10.0, 20.0, 22.0, 34.0]
    metrics = compute_regression_metrics(true_vals, est_vals)
    assert metrics["MAE"] == pytest.approx(2.5, abs=1e-6)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(7.0), abs=1e-6)
    assert metrics["R2"] == pytest.approx(1.0 - 28.0 / 180.0, abs=1e-6)


def test_regression_metrics_empty_input_raises():
    with pytest.raises(ValueError):
        compute_regression_metrics([], [])


def test_binary_confusion_matrix_manual_precision_recall():
    actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    predicted = [0, 0, 0, 1, 0, 1, 1, 1, 0, 1]
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    assert cm.tolist() == [[3, 1], [2, 4]]
    assert precision_score(actual, predicted, pos_label=1) == pytest.approx(0.8, abs=1e-6)
    assert recall_score(actual, predicted, pos_label=1) == pytest.approx(4 / 6, abs=1e-6)


def test_wine_confusion_matrix_total_matches_test_split():
    X, y = load_wine(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X_dev, y_dev)
    pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    assert cm.sum() == len(y_test)
    assert set(np.unique(pred)).issubset({0, 1, 2})


def test_depth_experiment_returns_expected_rows():
    X, y = load_wine(return_X_y=True)
    results = run_depth_experiment(X, y, depths=(1, 3, 5))
    assert len(results) == 3
    for row in results:
        assert 0.0 <= row["train_f1_mean"] <= 1.0
        assert 0.0 <= row["val_f1_mean"] <= 1.0