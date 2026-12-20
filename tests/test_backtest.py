import numpy as np
import pandas as pd
import pytest

from src.backtest import chronological_split, make_features


def test_forward_return_uses_next_close():
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0] * 5,
            "High": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0] * 5,
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0, 104.0] * 5,
            "Close": np.arange(100.0, 130.0),
        }
    )

    features = make_features(frame)
    expected = np.log(frame["Close"].iloc[26] / frame["Close"].iloc[25])

    assert features["forward_log_return"].iloc[0] == pytest.approx(expected)


def test_chronological_split_keeps_train_before_test():
    frame = pd.DataFrame({"timestamp": range(100)})

    train, test = chronological_split(frame, train_fraction=0.8)

    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(train) == 80
    assert len(test) == 20


def test_chronological_split_rejects_invalid_fraction():
    with pytest.raises(ValueError, match="between 0 and 1"):
        chronological_split(pd.DataFrame({"x": range(10)}), train_fraction=1)
