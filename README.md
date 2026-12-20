# XAU/USD Direction Model and Backtest

A reproducible research project that trains a logistic-regression classifier on hourly gold OHLC data and evaluates a simple long/short signal on a strictly later, chronological test period.

## What it does

- Downloads the hourly dataset from the pinned commit of [`xauusd-gold-data`](https://github.com/shikerkattiyar11-debug/xauusd-gold-data/commit/9bb02beaa8b9af82c59275e58ccc9a3cac2f757d).
- Builds lagged returns, rolling volatility/trend, and candle-shape features using information available at each candle close.
- Trains a standardized, class-balanced logistic-regression classifier on the first 80% of observations and evaluates on the remaining 20%.
- Reports out-of-sample accuracy, precision, recall, ROC-AUC, cumulative return, annualized Sharpe ratio, and maximum drawdown.
- Compares the strategy with a buy-and-hold test-period baseline and accounts for 5 basis points per unit of position turnover.

## Frozen out-of-sample results

These results were generated from the pinned data snapshot and are saved in [`results.json`](results.json). The chronological split used 6,608 training observations and 1,653 test observations from 2026-09-08 through 2026-12-19.

| Test metric | Result |
| --- | ---: |
| Accuracy | 0.484 |
| Precision | 0.450 |
| Recall | 0.430 |
| ROC-AUC | 0.471 |
| Strategy cumulative return (5 bps turnover cost) | -6.67% |
| Strategy annualized Sharpe ratio | -4.03 |
| Strategy maximum drawdown | -6.67% |
| Buy-and-hold cumulative return (no costs modeled) | -17.16% |

The classifier did not show predictive edge (test ROC-AUC below 0.5), and the strategy lost money over this test period. The baseline also lost money; the comparison is descriptive, not evidence of a profitable strategy.

## Exploratory walk-forward comparison

Run `python -m src.compare_models` to compare logistic regression, random forest, and histogram gradient boosting across 1-, 4-, 12-, and 24-bar prediction horizons. The five expanding time-series folds use 600 test observations and a horizon-sized gap. Candidate summaries and the selected candidate's fold-level results are saved in [`model_comparison.json`](model_comparison.json).

The top candidate was a 12-bar random forest with mean ROC-AUC 0.512, fold range 0.470-0.553, and mean accuracy 0.531. This candidate was selected from the same folds used to report the score, so the estimate is exploratory and potentially optimistic. It is not an untouched holdout result and does not change the original test result or show a profitable strategy.

## Run

```powershell
python -m pip install -r requirements.txt
python -m src.backtest
```

The script downloads the pinned CSV to `data/xauusd_1h.csv` (ignored by Git) and writes metrics to `results.json`. To evaluate another compatible OHLC CSV:

```powershell
python -m src.backtest --data path\to\your_data.csv --output results.json
```

Run the exploratory model comparison with:

```powershell
python -m src.compare_models
```

Run the tests with:

```powershell
python -m pytest
```

## Data and limitations

The source repository's collector uses Yahoo Finance's `GC=F` contract. This is gold-futures proxy data, not a direct spot XAU/USD feed. The test period is chronological and untouched during model fitting; the report records the source commit and split sizes. The simulation is educational research, excludes slippage, financing, and execution constraints, and is not investment advice or a guarantee of future performance.
