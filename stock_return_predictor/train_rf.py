"""Train a Random Forest regressor on the next-day log return."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .config import RF_PARAMS, get_paths
from .feature_engineering import feature_columns, load_features
from .splits import time_split


def train() -> tuple[RandomForestRegressor, pd.DataFrame]:
    paths = get_paths()
    paths.ensure()

    df = load_features()
    cols = feature_columns(df)
    train_df, val_df, test_df = time_split(df)

    X_train = train_df[cols].values
    y_train = train_df["y"].values

    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_train, y_train)

    preds = pd.DataFrame(index=df.index)
    preds["y_true"] = df["y"]
    preds["close"] = df["close"]
    preds["y_pred_rf"] = model.predict(df[cols].values)
    preds["split"] = np.where(
        df.index <= train_df.index.max(),
        "train",
        np.where(df.index <= val_df.index.max(), "val", "test"),
    )

    joblib.dump(model, paths.models_dir / "random_forest.joblib")
    importances = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    importances.to_csv(paths.reports_dir / "rf_feature_importance.csv", header=["importance"])

    return model, preds


if __name__ == "__main__":  # pragma: no cover
    _, preds = train()
    print(preds.tail())
