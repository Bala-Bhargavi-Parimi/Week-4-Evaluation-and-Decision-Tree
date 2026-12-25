import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier


def run_depth_experiment(X_dev, y_dev, depths=(1, 3, 5, None), cv=5, random_state=42):
    results = []
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=random_state)
        scores = cross_validate(
            model,
            X_dev,
            y_dev,
            cv=cv,
            scoring="f1_macro",
            return_train_score=True,
        )
        train_mean = float(scores["train_score"].mean())
        val_mean = float(scores["test_score"].mean())
        val_std = float(scores["test_score"].std())
        results.append(
            {
                "max_depth": "None" if depth is None else str(depth),
                "train_f1_mean": train_mean,
                "val_f1_mean": val_mean,
                "val_f1_std": val_std,
                "gap": train_mean - val_mean,
            }
        )
    return results


def compute_regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("Input arrays must not be empty.")
    if y_true.shape != y_pred.shape:
        raise ValueError("Input arrays must have the same shape.")
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if y_true.size >= 2 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    class_names = list(wine.target_names)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(
        f"Dataset: sklearn load_wine | Total={len(y)}, "
        f"Dev={len(y_dev)}, Test={len(y_test)}"
    )
    print("\n--- Controlled Depth Comparison (5-fold CV on Dev) ---")
    print(f"{'Depth':>6} | {'Train F1':>8} | {'Val F1':>8} | {'Val Std':>7} | {'Gap':>6}")
    print("-" * 48)
    depth_results = run_depth_experiment(X_dev, y_dev, depths=(1, 3, 5, None))
    for r in depth_results:
        print(
            f"{r['max_depth']:>6} | {r['train_f1_mean']:>8.4f} | "
            f"{r['val_f1_mean']:>8.4f} | {r['val_f1_std']:>7.4f} | {r['gap']:>6.4f}"
        )

    labels = [r["max_depth"] for r in depth_results]
    train_scores = [r["train_f1_mean"] for r in depth_results]
    val_scores = [r["val_f1_mean"] for r in depth_results]
    x_pos = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x_pos - width / 2, train_scores, width, label="Train Macro F1")
    ax.bar(x_pos + width / 2, val_scores, width, label="CV Val Macro F1")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Wine Decision Tree: Train vs. CV Validation Macro F1")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig("tree_depth_comparison.png", dpi=150)
    plt.close()

    param_grid = {"max_depth": [1, 3, 5], "min_samples_leaf": [1, 3, 5]}
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
    )
    grid.fit(X_dev, y_dev)
    print("\n--- GridSearchCV Results (Dev only) ---")
    print("Best params:", grid.best_params_)
    print(f"Best CV Macro F1: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n--- Final Held-Out Test Evaluation (X_test) ---")
    print(f"Confusion Matrix (rows=true, cols=pred; labels={class_names}):")
    print(cm)
    print(f"Total samples in CM: {cm.sum()} (expected {len(y_test)})")
    print(f"Test Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0
        )
    )

    true_vals = np.array([12.0, 18.0, 24.0, 30.0])
    est_vals = np.array([10.0, 20.0, 22.0, 34.0])
    reg_metrics = compute_regression_metrics(true_vals, est_vals)
    print("--- Separate Regression Metrics Check ---")
    print(
        f"MAE={reg_metrics['MAE']:.4f}, "
        f"RMSE={reg_metrics['RMSE']:.4f}, "
        f"R2={reg_metrics['R2']:.4f}"
    )


if __name__ == "__main__":
    main()