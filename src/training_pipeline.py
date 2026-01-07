import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "bool"]).columns.tolist()
    if "Customer ID" in categorical_cols:
        categorical_cols.remove("Customer ID")

    numerical_transformer = SimpleImputer(strategy="median")
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def train_and_evaluate(data_path: Path) -> tuple[LogisticRegression, ColumnTransformer, dict]:
    df = pd.read_csv(data_path)
    X = df.drop("Churn Label", axis=1)
    y = df["Churn Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model = LogisticRegression(random_state=42, solver="liblinear")
    model.fit(X_train_processed, y_train)

    y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
    y_pred = model.predict(X_test_processed)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "f1": float(f1_score(y_test, y_pred, pos_label="Yes")),
    }
    return model, preprocessor, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn model and save artifacts.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/telco.csv"),
        help="Path to the raw telco CSV file.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("logistic_regression_model.joblib"),
        help="Output path for the trained model artifact.",
    )
    parser.add_argument(
        "--preprocessor-out",
        type=Path,
        default=Path("preprocessor.joblib"),
        help="Output path for the preprocessor artifact.",
    )
    args = parser.parse_args()

    model, preprocessor, metrics = train_and_evaluate(args.data)
    joblib.dump(model, args.model_out)
    joblib.dump(preprocessor, args.preprocessor_out)

    print("Training complete.")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"Saved model to: {args.model_out}")
    print(f"Saved preprocessor to: {args.preprocessor_out}")


if __name__ == "__main__":
    main()
