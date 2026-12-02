import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load Breast Cancer dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset shape:", X.shape)

print("\nClass distribution:")
print(y.value_counts())

print("\nFirst five records:")
print(X.head())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

decision_tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

bagging_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),
    n_estimators=100,
    max_samples=0.8,
    bootstrap=True,
    n_jobs=-1,
    random_state=42
)

adaboost_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=1,
        random_state=42
    ),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

gradient_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

models = {
    "Decision Tree": decision_tree,
    "Bagging": bagging_model,
    "AdaBoost": adaboost_model,
    "Gradient Boosting": gradient_model
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(name, "training completed")

results = []
 
for name, model in models.items():
 
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
 
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })
 
results_df = pd.DataFrame(results)
 
print("MODEL PERFORMANCE COMPARISON")
 
print(
    results_df.round(4)
)

 
metrics = [

    "Accuracy",

    "Precision",

    "Recall",

    "F1 Score",

    "ROC-AUC"

]
 
results_plot = results_df.set_index("Model")[metrics]
 
results_plot.plot(

    kind="bar",

    figsize=(12, 6),

    ylim=(0, 1.05),

    rot=15

)
 
plt.title("Performance Comparison: Ensemble Learning")

plt.ylabel("Performance Score")

plt.xlabel("Machine Learning Algorithms")

plt.legend(loc="lower right")

plt.grid(axis="y", alpha=0.3)
 
plt.tight_layout()

plt.show()
 
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
 
for ax, (name, model) in zip(axes.flatten(), models.items()):
 
    y_pred = model.predict(X_test)
 
    cm = confusion_matrix(y_test, y_pred)
 
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=data.target_names,
        yticklabels=data.target_names
    )
 
    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
 
plt.tight_layout()
plt.show()