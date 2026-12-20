import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "xauusd_1h.csv"
RESULTS_PATH = ROOT / "results.json"
DATA_COMMIT = "9bb02beaa8b9af82c59275e58ccc9a3cac2f757d"
DATA_URL = (
    "https://raw.githubusercontent.com/shikerkattiyar11-debug/"
    f"xauusd-gold-data/{DATA_COMMIT}/data/xauusd_1h.csv"
)
REQUIRED_COLUMNS = ("Datetime", "Open", "High", "Low", "Close")
FEATURE_COLUMNS = (
    "return_0",
    "return_1",
    "return_3",
    "return_6",
    "return_12",
    "return_24",
    "volatility_6",
    "volatility_12",
    "volatility_24",
    "trend_6",
    "trend_12",
    "trend_24",
    "candle_range",
    "candle_body",
)
TRANSACTION_COST_BPS = 5.0
LONG_THRESHOLD = 0.55
SHORT_THRESHOLD = 0.45
ANNUALIZATION_FACTOR = 24 * 252


def download_data(path: Path = DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(DATA_URL, timeout=30) as response:
            path.write_bytes(response.read())
    return path


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame["Datetime"] = pd.to_datetime(frame["Datetime"], errors="coerce")
    for column in ("Open", "High", "Low", "Close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = (
        frame.dropna(subset=REQUIRED_COLUMNS)
        .drop_duplicates(subset="Datetime")
        .sort_values("Datetime")
        .reset_index(drop=True)
    )
    if frame.empty or (frame["Close"] <= 0).any():
        raise ValueError("Dataset must contain positive closing prices.")
    return frame


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    close = frame["Close"].astype(float)
    log_return = np.log(close).diff()
    features = pd.DataFrame(index=frame.index)
    if "Datetime" in frame.columns:
        features["Datetime"] = pd.to_datetime(frame["Datetime"])
    for lag in (0, 1, 3, 6, 12, 24):
        features[f"return_{lag}"] = log_return.shift(lag)
    for window in (6, 12, 24):
        features[f"volatility_{window}"] = log_return.rolling(window).std()
        moving_average = close.rolling(window).mean()
        features[f"trend_{window}"] = close / moving_average - 1
    features["candle_range"] = (frame["High"] - frame["Low"]) / close
    features["candle_body"] = (frame["Close"] - frame["Open"]) / frame["Open"]
    features["forward_log_return"] = np.log(close.shift(-1) / close)
    features["target_up"] = (features["forward_log_return"] > 0).astype(int)
    return features.dropna().reset_index(drop=True)


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    split_at = int(len(frame) * train_fraction)
    if split_at == 0 or split_at == len(frame):
        raise ValueError("The chronological split requires train and test rows.")
    return frame.iloc[:split_at].copy(), frame.iloc[split_at:].copy()


def sharpe_ratio(returns: pd.Series) -> float | None:
    volatility = returns.std(ddof=1)
    if not np.isfinite(volatility) or volatility == 0:
        return None
    return float(returns.mean() / volatility * np.sqrt(ANNUALIZATION_FACTOR))


def equity_metrics(log_returns: pd.Series) -> dict:
    equity = np.exp(log_returns.cumsum())
    drawdown = equity / equity.cummax() - 1
    return {
        "cumulative_return_pct": float((equity.iloc[-1] - 1) * 100),
        "annualized_sharpe": sharpe_ratio(log_returns),
        "max_drawdown_pct": float(drawdown.min() * 100),
    }


def run_backtest(path: Path = DATA_PATH) -> dict:
    raw = load_data(path)
    feature_frame = make_features(raw)
    train, test = chronological_split(feature_frame)
    if len(train) < 100 or len(test) < 50:
        raise ValueError("At least 100 training and 50 test observations are required.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )
    model.fit(train.loc[:, FEATURE_COLUMNS], train["target_up"])
    probabilities = model.predict_proba(test.loc[:, FEATURE_COLUMNS])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    positions = np.where(
        probabilities >= LONG_THRESHOLD,
        1,
        np.where(probabilities <= SHORT_THRESHOLD, -1, 0),
    )

    forward_returns = test["forward_log_return"].reset_index(drop=True)
    position_series = pd.Series(positions, dtype=float)
    turnover = position_series.diff().abs()
    turnover.iloc[0] = abs(position_series.iloc[0])
    strategy_returns = (
        position_series * forward_returns
        - turnover * (TRANSACTION_COST_BPS / 10_000)
    )

    metrics = {
        "data": {
            "source": "shikerkattiyar11-debug/xauusd-gold-data, hourly OHLCV",
            "source_commit": DATA_COMMIT,
            "rows_after_feature_warmup": int(len(feature_frame)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_start": test["Datetime"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
            "test_end": test["Datetime"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        },
        "model": {
            "algorithm": "StandardScaler + class-balanced Logistic Regression",
            "features": list(FEATURE_COLUMNS),
            "test_accuracy": float(accuracy_score(test["target_up"], predictions)),
            "test_precision": float(
                precision_score(test["target_up"], predictions, zero_division=0)
            ),
            "test_recall": float(
                recall_score(test["target_up"], predictions, zero_division=0)
            ),
            "test_roc_auc": float(roc_auc_score(test["target_up"], probabilities)),
        },
        "strategy": {
            **equity_metrics(strategy_returns),
            "long_threshold": LONG_THRESHOLD,
            "short_threshold": SHORT_THRESHOLD,
            "transaction_cost_bps_per_position_unit": TRANSACTION_COST_BPS,
            "position_changes": int(turnover.gt(0).sum()),
        },
        "buy_and_hold_test_baseline": equity_metrics(forward_returns),
        "limitations": [
            "The source data is Yahoo Finance GC=F gold-futures data, not a spot XAU/USD feed.",
            "The backtest is a simplified research simulation and excludes slippage, financing, and execution constraints.",
            "Results are historical and are not investment advice or a guarantee of future performance.",
        ],
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a chronological XAU/USD gold-futures direction model."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    data_path = download_data(args.data)
    results = run_backtest(data_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
