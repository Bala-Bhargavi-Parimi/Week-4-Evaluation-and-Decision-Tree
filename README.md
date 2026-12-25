# Week 4: Evaluation and Decision Tree

## Purpose & Limitations
Compares shallow and unrestricted `DecisionTreeClassifier` models on `load_wine` using stratified splits and 5-fold cross-validation (`f1_macro`). The held-out test set (`X_test`) is reserved for one final evaluation only.

**Limitations:** `load_wine` has 178 rows (36 in the 20% test split), so single misclassifications noticeably shift class recall and macro F1.

## Data Provenance
- **Classification:** Built-in scikit-learn `load_wine` (`lesson.py` uses `load_iris`).
- **Regression check:** 4-row workshop example (`true = [12, 18, 24, 30]`, `estimate = [10, 20, 22, 34]`).

## Setup & Execution
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python lesson.py
python wine_tree_evaluation.py
pytest -v