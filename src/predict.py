
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "final_model.cbm"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"

OUTPUT_PATH = ROOT / "validation_predictions.csv"


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def prepare_features(df):
    """
    Apply the same feature engineering used during model training.
    """

    X = df.drop(
        columns=[
            "load_id",
            "posted_rate",
            "rate_per_mile",
            "rate_category"
        ],
        errors="ignore"
    ).copy()

    # Date-based features
    X["date"] = pd.to_datetime(X["date"], errors="raise")

    X["month"] = X["date"].dt.month
    X["day_of_week"] = X["date"].dt.dayofweek
    X["day_of_month"] = X["date"].dt.day
    X["day_of_year"] = X["date"].dt.dayofyear

    X.drop(columns=["date"], inplace=True)

    # Weight-based features
    X["abs_weight"] = X["weight"].abs()

    X["weight_type"] = np.select(
        [
            X["weight"].isna(),
            X["weight"] < 0
        ],
        [
            "Missing",
            "Negative"
        ],
        default="Positive"
    )

    # Route feature
    X["route"] = (
        X["pickup"].fillna("Missing").astype(str)
        + " -> "
        + X["delivery"].fillna("Missing").astype(str)
    )

    # Categorical features
    categorical_cols = [
        "pickup",
        "delivery",
        "equipment",
        "weight_type",
        "route"
    ]

    for col in categorical_cols:
        X[col] = X[col].fillna("Missing").astype(str)

    return X


# --------------------------------------------------
# MAIN PREDICTION PIPELINE
# --------------------------------------------------

def main():

    # 1. Check required files
    required_files = [
        MODEL_PATH,
        VALIDATION_PATH,
        TEMPLATE_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # 2. Load validation data and template
    validation = pd.read_csv(VALIDATION_PATH)
    template = pd.read_csv(TEMPLATE_PATH)

    print("Validation rows:", len(validation))
    print("Template rows:", len(template))

    # 3. Check required ID columns
    if "load_id" not in validation.columns:
        raise ValueError("load_id missing from validation data.")

    if "load_id" not in template.columns:
        raise ValueError("load_id missing from prediction template.")

    # 4. Check duplicate IDs
    if validation["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id found in validation data.")

    if template["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id found in prediction template.")

    # 5. Check that both files contain the same IDs
    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError(
            "Validation IDs do not match template IDs."
        )

    # 6. Load trained CatBoost model
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))

    print("\nCatBoost model loaded successfully.")

    # 7. Prepare features
    X = prepare_features(validation)

    # 8. Verify model features
    model_features = model.feature_names_

    missing_features = set(model_features) - set(X.columns)

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Preserve exact feature names and order
    X = X[model_features]

    print("Number of model features:", len(model_features))

    # 9. Check for missing feature values
    if X.isna().any().any():
        print("Warning: Missing feature values detected.")

    # 10. Generate predictions
    predictions = model.predict(X)

    # 11. Create prediction mapping
    prediction_map = pd.DataFrame({
        "load_id": validation["load_id"],
        "predicted_rate": predictions
    })

    # 12. Match predictions with template order
    submission = template[["load_id"]].merge(
        prediction_map,
        on="load_id",
        how="left",
        validate="one_to_one"
    )

    # 13. Ensure exact required column order
    submission = submission[
        ["load_id", "predicted_rate"]
    ]

    # 14. Validate predictions
    if submission["predicted_rate"].isna().any():
        raise ValueError(
            "Some validation loads have missing predictions."
        )

    if not np.isfinite(
        submission["predicted_rate"].to_numpy()
    ).all():
        raise ValueError(
            "Invalid prediction values detected."
        )

    if (submission["predicted_rate"] <= 0).any():
        raise ValueError(
            "Non-positive predictions detected."
        )

    if len(submission) != 12000:
        raise ValueError(
            f"Expected 12,000 predictions, got {len(submission)}."
        )

    # 15. Save final submission CSV
    submission.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # 16. Display final results
    print("\nPrediction completed successfully!")
    print("Saved to:", OUTPUT_PATH)
    print("Output shape:", submission.shape)
    print(
        "Missing predictions:",
        submission["predicted_rate"].isna().sum()
    )

    print(
        "Minimum predicted rate:",
        round(submission["predicted_rate"].min(), 2)
    )

    print(
        "Maximum predicted rate:",
        round(submission["predicted_rate"].max(), 2)
    )

    print("\nSubmission preview:")
    print(submission.head())


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()

