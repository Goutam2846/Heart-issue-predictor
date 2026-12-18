from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "health_predictor.joblib"

# Later, change this to match your Kaggle CSV's target column name
TARGET_COL = "HeartDisease"


def load_data() -> tuple[pd.DataFrame, pd.Series, str]:
    if DATA_PATH.exists():
        print(f"Loading Kaggle dataset from: {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        if TARGET_COL not in df.columns:
            raise ValueError(
                f"TARGET_COL='{TARGET_COL}' not found. Available columns: {df.columns.tolist()}"
            )
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        return X, y, TARGET_COL

    print(
        f"No CSV found at {DATA_PATH}. "
        "Using built-in Breast Cancer dataset so you can test right away..."
    )
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target.map({0: "Malignant", 1: "Benign"})
    return X, y, "Diagnosis"


def main() -> None:
    X, y, target_name = load_data()

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    print(f"\nModel Accuracy: {accuracy_score(y_test, preds):.3f}\n")
    print(classification_report(y_test, preds))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "features": X.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_defaults": {col: round(float(X[col].median()), 3) for col in num_cols},
        "cat_options": {
            col: sorted(X[col].dropna().astype(str).unique().tolist())
            for col in cat_cols
        },
        "target_name": target_name,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()