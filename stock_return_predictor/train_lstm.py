"""Train a small LSTM regressor on a rolling window of features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import LSTM_PARAMS, LSTM_WINDOW, RANDOM_STATE, get_paths
from .feature_engineering import feature_columns, load_features
from .splits import time_split


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _make_windows(values: np.ndarray, y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Slide a fixed-size window over the feature matrix.

    Each window ending at index t -> predicts y[t]. y[t] is the next-day
    return (already shifted at feature-build time), so this stays
    leakage-free.
    """
    xs, ys = [], []
    for t in range(window - 1, len(values)):
        xs.append(values[t - window + 1 : t + 1])
        ys.append(y[t])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _standardise(train: np.ndarray, others: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    train_s = (train - mu) / sd
    others_s = [(o - mu) / sd for o in others]
    return train_s, others_s, mu, sd


def train() -> tuple[LSTMRegressor, pd.DataFrame]:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    paths = get_paths()
    paths.ensure()

    df = load_features()
    cols = feature_columns(df)
    train_df, val_df, test_df = time_split(df)

    X_tr_raw = train_df[cols].values.astype(np.float32)
    X_va_raw = val_df[cols].values.astype(np.float32)
    X_te_raw = test_df[cols].values.astype(np.float32)

    X_tr_s, (X_va_s, X_te_s), mu, sd = _standardise(X_tr_raw, [X_va_raw, X_te_raw])

    y_tr = train_df["y"].values.astype(np.float32)
    y_va = val_df["y"].values.astype(np.float32)
    y_te = test_df["y"].values.astype(np.float32)

    Xw_tr, yw_tr = _make_windows(X_tr_s, y_tr, LSTM_WINDOW)
    Xw_va, yw_va = _make_windows(X_va_s, y_va, LSTM_WINDOW)
    Xw_te, yw_te = _make_windows(X_te_s, y_te, LSTM_WINDOW)

    model = LSTMRegressor(
        n_features=X_tr_s.shape[1],
        hidden_size=LSTM_PARAMS["hidden_size"],
        num_layers=LSTM_PARAMS["num_layers"],
        dropout=LSTM_PARAMS["dropout"],
    )
    opt = torch.optim.Adam(model.parameters(), lr=LSTM_PARAMS["lr"])
    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xw_tr), torch.from_numpy(yw_tr)),
        batch_size=LSTM_PARAMS["batch_size"],
        shuffle=True,
    )

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    history = []
    for epoch in range(LSTM_PARAMS["epochs"]):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(Xw_va))
            val_loss = float(loss_fn(val_pred, torch.from_numpy(yw_va)))
        history.append({"epoch": epoch, "val_mse": val_loss})
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= LSTM_PARAMS["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_tr = model(torch.from_numpy(Xw_tr)).numpy()
        pred_va = model(torch.from_numpy(Xw_va)).numpy()
        pred_te = model(torch.from_numpy(Xw_te)).numpy()

    # Realign predictions to the *last* index of each window.
    pred_index_tr = train_df.index[LSTM_WINDOW - 1 :]
    pred_index_va = val_df.index[LSTM_WINDOW - 1 :]
    pred_index_te = test_df.index[LSTM_WINDOW - 1 :]

    preds = pd.DataFrame(index=df.index)
    preds["y_pred_lstm"] = np.nan
    preds.loc[pred_index_tr, "y_pred_lstm"] = pred_tr
    preds.loc[pred_index_va, "y_pred_lstm"] = pred_va
    preds.loc[pred_index_te, "y_pred_lstm"] = pred_te

    torch.save(
        {
            "state_dict": model.state_dict(),
            "mu": mu,
            "sd": sd,
            "feature_columns": cols,
            "config": LSTM_PARAMS,
        },
        paths.models_dir / "lstm.pt",
    )
    pd.DataFrame(history).to_csv(paths.reports_dir / "lstm_training_history.csv", index=False)

    return model, preds


if __name__ == "__main__":  # pragma: no cover
    _, preds = train()
    print(preds.dropna().tail())
