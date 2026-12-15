# =================================================
# PROJECT 1: STUDENT MARKS PREDICTION (Day 7)
# Linear + Logistic Regression
# =================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report

print("========== PROJECT 1: STUDENT MARKS ==========")

# 1. Dataset
data1 = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    "previous_marks": [30, 35, 40, 45, 52, 58, 65, 70, 78, 85],
    "marks": [32, 38, 45, 52, 60, 66, 74, 81, 88, 94]
}
df = pd.DataFrame(data1)
df["passed"] = df["marks"].apply(lambda x: 1 if x >= 40 else 0)
print(df.head())

# 2. Linear Regression - Marks Prediction
X = df[["study_hours"]]
y = df["marks"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\n--- Linear Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("7.5 hours padicha marks:", model.predict([[7.5]]))

plt.scatter(X, y, label="Actual")
plt.plot(X, model.predict(X), color="red", label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()

# 3. Logistic Regression - Pass / Fail
X2 = df[["study_hours", "attendance", "previous_marks"]]
y2 = df["passed"]
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.3, random_state=42)

model2 = LogisticRegression()
model2.fit(X2_train, y2_train)
y2_pred = model2.predict(X2_test)
print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y2_test, y2_pred))
print("Confusion Matrix:\n", confusion_matrix(y2_test, y2_pred))
print(classification_report(y2_test, y2_pred))
print("New Student (6 hrs, 80 att, 60 prev) Pass/Fail:", model2.predict([[6, 80, 60]]))

# =================================================
# PROJECT 2: IRIS FLOWER CLASSIFICATION (Day 8)
# KNN + Decision Tree + Random Forest
# =================================================
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("\n\n========== PROJECT 2: IRIS FLOWER ==========")

# 1. Dataset load
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

# 2. Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.2, random_state=42, stratify=y_iris
)

# 3. 3 Models
models = {
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# 4. Compare pannrom
for name, clf in models.items():
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    print(f"\n========== {name} ==========")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=iris.target_names))

print("New flower [5.1, 3.5, 1.4, 0.2]:", iris.target_names[models["Random Forest"].predict([[5.1, 3.5, 1.4, 0.2]])[0]])