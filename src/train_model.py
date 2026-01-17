import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, recall_score


# 1. Load cleaned dataset
# =======================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "booking_cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully")
print(df.shape)


# 2. Define target & features
# ===========================

TARGET = "is_canceled"

# Columns that cause data leakage (information known after cancellation happens)
LEAKAGE_COLS = [
    "reservation_status",
    "reservation_status_date"
]

X = df.drop(columns=[TARGET] + LEAKAGE_COLS)
y = df[TARGET]

print("Leakage columns removed:", LEAKAGE_COLS)


# 3. Identify feature types
# =========================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))


# 4. Preprocessing pipeline
# =========================

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 5. Train-test split
# ===================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# 6. Baseline model: Logistic Regression
# ======================================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])



# 7. Train model
# ===============

clf.fit(X_train, y_train)


# 8. Evaluation
# =============

y_pred = clf.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

recall = recall_score(y_test, y_pred)
print(f"Recall (Canceled Class): {recall:.2f}")


# 9. Model Comparison: Random Forest
# ==================================

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf_clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", rf_model)
])

# Train Random Forest
rf_clf.fit(X_train, y_train)

# Evaluate Random Forest
y_pred_rf = rf_clf.predict(X_test)

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))

rf_recall = recall_score(y_test, y_pred_rf)
print(f"Random Forest Recall (Canceled Class): {rf_recall:.2f}")