from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, stratify=y
)
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {"max_depth": [1, 2, 3, 5]},
    cv=5,
    scoring="f1_macro",
)
search.fit(X_train, y_train)
pred = search.predict(X_test)

print("Best params:", search.best_params_)
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))