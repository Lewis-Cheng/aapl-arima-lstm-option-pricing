# AAPL Time-Series Forecasting & Option Pricing Simulation

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20LSTM-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-Auto--ARIMA-1F77B4)](https://www.statsmodels.org/)
[![SciPy](https://img.shields.io/badge/Quant-Monte%20Carlo%20%26%20Black--Scholes-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)

A quantitative finance and stochastic simulation project combining **Apple Inc. (AAPL) weekly price forecasting** (Auto-ARIMA & Hybrid ARIMA-LSTM), **volatility estimation**, **European option pricing** (Monte Carlo Geometric Brownian Motion vs. closed-form Black-Scholes), and a standalone **object-oriented Blackjack simulation**.

---

## Core Components

### 1. AAPL Weekly Price Forecasting (`ARIMA_Final.py`, `ARIMA_LSTM.py`, `ARIMA_LSTM_final.py`)
- **Weekly Resampling & Preprocessing (`data_preprocess.py`)**: Converts daily Yahoo Finance OHLCV CSV exports into weekly series and computes weekly log/percentage returns and **Parkinson range-based volatility**.
- **Auto-ARIMA Baseline**: Automatic differencing order selection and parameter fitting via `pmdarima` / `statsmodels`.
- **Hybrid ARIMA-LSTM Residual Forecasting (`ARIMA_LSTM_final.py`, `ARIMA_LSTM.py`)**:
  1. Fits an ARIMA model to capture linear autocorrelation structure.
  2. Extracts in-sample residuals and applies **Gaussian noise residual augmentation** (`augment_residuals`) with sliding windows.
  3. Trains a Keras LSTM neural network to learn non-linear residual dynamics.
  4. Combines ARIMA forecasts + recursive LSTM residual predictions out of sample.

### 2. Volatility & European Option Pricing
- Estimates annualized drift and volatility from weekly historical returns (`get_drift_and_volatility`).
- Compares **Monte Carlo simulation under Geometric Brownian Motion (GBM)** against analytical **Black-Scholes** European option pricing formulas (`scipy.stats.norm`).

### 3. Blackjack Stochastic Simulation (`blackjack_BasicModel_TESTING.ipynb`)
- Clean OOP prototype modeling card decks (`deck`), shuffling, drawing, state adjustment, and interactive gameplay testing for discrete-event simulation experiments.

---

## Dataset Summary

| File | Daily Rows | Date Range | Schema |
|---|---:|---|---|
| `apple_train.csv` | 2,264 | **2015-01-02 to 2023-12-29** | AAPL OHLCV (`yfinance` multi-header export) |
| `apple_test.csv` | 311 | **2024-01-02 to 2025-03-28** | AAPL OHLCV (`yfinance` multi-header export) |

---

## Reports & Documentation
- [Final report.pdf](Final%20report.pdf) — Full written project report (methodology, figures, option pricing comparisons, and conclusions).
- [sim_mock.pdf](sim_mock.pdf) — Supporting simulation mock/study report.

---

## Repository Structure

```text
aapl-arima-lstm-option-pricing/
├── ARIMA_LSTM_final.py              # Hybrid ARIMA-LSTM recursive forecasting pipeline
├── ARIMA_LSTM.py                    # Hybrid model with drift/volatility & option pricing
├── ARIMA_Final.py                   # Exploratory Auto-ARIMA & volatility script
├── data_preprocess.py               # OHLCV cleaning, weekly resampling & Parkinson vol
├── apple_train.csv                  # AAPL training data (2015–2023)
├── apple_test.csv                   # AAPL test data (2024–2025)
├── blackjack_BasicModel_TESTING.ipynb # OOP Blackjack simulation prototype
├── experiments/
│   ├── hybrid_lstm_draft.py         # Earlier draft (renamed from draft.txt)
│   └── hybrid_lstm_processing.py    # Earlier processing script (renamed from processing.txt)
├── Final report.pdf                 # Full project report
└── sim_mock.pdf                     # Supporting simulation report
```

---

## Quick Start

```bash
git clone https://github.com/Lewis-Cheng/aapl-arima-lstm-option-pricing.git
cd aapl-arima-lstm-option-pricing

pip install pandas numpy yfinance matplotlib seaborn scipy scikit-learn pmdarima statsmodels tensorflow joblib jupyter

# Run hybrid ARIMA-LSTM forecasting pipeline
python ARIMA_LSTM_final.py

# Open Blackjack simulation notebook
jupyter notebook blackjack_BasicModel_TESTING.ipynb
```

> *Transparency note:* `ARIMA_Final.py` and the scripts under `experiments/` are exploratory/draft versions kept for provenance; `ARIMA_LSTM_final.py` and `ARIMA_LSTM.py` are the primary runnable implementations.

---

## Author
Authored by [Lewis Cheng](https://github.com/Lewis-Cheng).
