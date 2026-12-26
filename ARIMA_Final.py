import pmdarima
import pandas as pd
import numpy as np
import yfinance as yf
import warnings
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pmdarima as pm
from pmdarima.arima.utils import ndiffs
import joblib

warnings.simplefilter(action='ignore', category=FutureWarning)
print("Pmdarima version:", pmdarima.__version__)

apple_train = yf.download("AAPL" , start="2015-01-01" , end = "2023-12-31")
apple_test = yf.download("AAPL" , start="2024-01-01" , end = "2025-03-31")

apple_train.to_csv('apple_train.csv',index=True)
apple_test.to_csv('apple_test.csv',index=True)

def process(file_name):
    """
    Data preprocessing.
    Parameter: csv_file
    """

    df = pd.read_csv(file_name)
    df = df.reset_index()
    df = df.rename(columns={'Price': 'Date'})
    df = df.iloc[2:]
    df = df.drop(columns=['index'])
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df.loc[:, df.columns != 'Date'] = df.loc[:, df.columns != 'Date'].apply(pd.to_numeric, errors='coerce')
    return df

def resample_to_weekly(df):
    """
    Converting all features in to weekly scaled.
    Parameter: DataFrame
    """

    df = df.set_index('Date')
    weekly_df = df.resample('W-FRI').agg({
        'Year': 'first',
        'Close': 'mean',
        'High': 'max',            # Highest price of the week
        'Low': 'min',             # Lowest price of the week
        'Open': 'first',          # First opening price of the week
        'Volume': 'sum',          # Total volume of the week
    })
    return weekly_df

def volatility_cal(df):
    """
    Calculating 1. Weekly Returns Weekly Volatility 2. Annual Volatility
    """

    # Convert columns to numeric (handles strings/objects)
    df = df.copy()
    numeric_cols = ['Close', 'High', 'Low', 'Open']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Calculate Weekly Returns
    df['Weekly_Return'] = (df['Close'] - df['Open']) / df['Open']

    # Calculate Parkinson Volatility (with safeguards)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_hl = np.log(df['High'] / df['Low'])
    parkinson_vol = np.sqrt((1 / (4 * np.log(2))) * (log_hl ** 2))
    parkinson_vol = np.nan_to_num(parkinson_vol, nan=0.0, posinf=0.0, neginf=0.0)

    df['Daily_Volatility'] = parkinson_vol/ np.sqrt(5)

    df['Parkinson_Volatility'] = parkinson_vol    #weekly: response

    df['Annual_Volatility'] = df['Daily_Volatility'] * np.sqrt(252)

    return df

def calculate_volatility(df):    #not yet used
    """
    Calculating 1. Volatility
    Parameter: DataFame
    """
    df['Volatility'] = df['Return'].rolling(window=5).std() * np.sqrt(5)

    return df

# 1. Preprocessed
apple_train_processed = process('apple_train.csv')
apple_test_processed = process('apple_test.csv')

# 2. Resampling to weekly
apple_train_val = resample_to_weekly(apple_train_processed)
apple_test_val = resample_to_weekly(apple_test_processed)

# 3. Getting the volatility
A_vola_Train = volatility_cal(apple_train_val)
A_vola_Test = volatility_cal(apple_test_val)

A_vola_Train.to_csv('A_vola_Train.csv', index=True)
A_vola_Test.to_csv('A_vola_Test.csv', index=True)

#------------------------------------------------------------------
A_vola_Train['Volume'] = A_vola_Train['Volume'].astype('float64')
A_vola_Test['Volume'] = A_vola_Test['Volume'].astype('float64')

#-------------------------------------------------------------------

# Determine optimal differencing
d_val = ndiffs(A_vola_Train['Close'], test='adf')

# Fit Auto ARIMA
model = pm.auto_arima(
    A_vola_Train['Close'],
    d=d_val,
    start_p=0, max_p=15,
    start_q=0, max_q=15,
    stepwise=False,
    max_order=30,
    trace=True,
    seasonal=False,
    error_action='ignore',
    suppress_warnings=True
)

print('Best Model Parameters:', model.order)

#------------------------------------------------------------------

ARIMA_model = pm.ARIMA(order = model.order)
ARIMA_model.fit(A_vola_Train['Close'])
joblib.dump(ARIMA_model, "ARIMA_model_3.pkl")

#------------------------------------------------------------------
ARIMA_model = joblib.load("ARIMA_model_3.pkl")

n_test = len(A_vola_Test)
forecast, conf_int = ARIMA_model.predict(n_periods=n_test, return_conf_int=True)
print(ARIMA_model)

#-------------------------------------------------------------------
def plot_result(model, train_df, test_df, col_name='Close'):
    """
    Plot the results of the ARIMA model.
    Parameters: model (trained ARIMA model), training set, test set, column name (response variable)
    """
    
    # In-sample fitted values
    train_pred = model.predict_in_sample(return_in_sample=True)

    # Forecast
    n_periods = len(test_df)
    test_pred, conf = model.predict(n_periods=n_periods, return_conf_int=True)

    # Align fitted index
    fitted_index = train_df.index[-len(train_pred):]

    # Plot
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.plot(train_df.index, train_df[col_name], label='Train Actual', color='blue')
    ax.plot(fitted_index, train_pred, color='green', label='Fitted Values')
    ax.plot(test_df.index, test_df[col_name], label='Test Actual', color='black', linestyle='--')
    ax.plot(test_df.index, test_pred, label='Forecast', color='orange')
    ax.fill_between(test_df.index, conf[:, 0], conf[:, 1], color='red', alpha=0.1)
    ax.axvline(x=test_df.index[0], color='gray', linestyle='--', label='Train/Test Split')

    ax.legend()
    plt.title('Actual vs Fitted vs Forecasted Values')
    plt.xlabel('Date')
    plt.ylabel(col_name)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Evaluation
    y_true = test_df[col_name].values
    rmse = np.sqrt(mean_squared_error(y_true, test_pred))
    mae = mean_absolute_error(y_true, test_pred)

    return rmse, mae
rmse, mae = plot_result(ARIMA_model, A_vola_Train, A_vola_Test, col_name='Close')

print("Root Mean Squared Error (RMSE):", rmse)
print("Mean Absolute Error (MAE):", mae)

#--------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats

# Assume `residuals` is a pandas Series or NumPy array of model residuals
# Example: residuals = model_fit.resid

def plot_residual_diagnostics(residuals):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    # Histogram
    sns.histplot(residuals, kde=False, bins=30, ax=ax[0, 0], color='steelblue')
    ax[0, 0].set_title("Residual Histogram")

    # Q-Q Plot
    sm.qqplot(residuals, line='s', ax=ax[0, 1])
    ax[0, 1].set_title("Q-Q Plot of Residuals")

    # ACF Plot
    plot_acf(residuals, lags=40, alpha=0.05, ax=ax[1, 0])
    ax[1, 0].set_title("Autocorrelation")

    # Empty subplot (optional, or use for another diagnostic)
    ax[1, 1].axis('off')

    plt.tight_layout()
    plt.show()

# Call the function with your residuals
plot_residual_diagnostics(model_fit.resid)

#--------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings("ignore")

# === Step 1: Use 'Close' prices from your prepared Apple data
dfa = A_vola_Train.reset_index()[['Date', 'Close']].rename(columns={'Close': 'Open'})
dfa['Date'] = pd.to_datetime(dfa['Date'])

# === Step 2: Plot the full Apple stock price (weekly)
# Combine train and test for plotting
combined = pd.concat([
    A_vola_Train[['Close']].copy(), 
    A_vola_Test[['Close']].copy()
])
combined = combined.rename(columns={'Close': 'Open'})
combined = combined.reset_index()

# Calculate the index where the test set starts
split_index = len(A_vola_Train)

# Plot the full series with correct split
plt.figure(figsize=(14, 5), dpi=100)
plt.plot(combined['Date'], combined['Open'], label='Apple Weekly Close')
plt.vlines(combined['Date'].iloc[split_index], 0, combined['Open'].max(), 
           linestyles='--', colors='gray', label='Train/Test split (2024)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.title('Apple Stock Price (Weekly) with Actual Train/Test Split')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# === Step 3: Train/Test Split
series = dfa['Open'].dropna()
X = series.values
#train_size = int(len(X) * 0.70)
#train, test = X[:train_size], X[train_size:]

# === Step 4: Recursive ARIMA Forecasting
history = list(train)
predictions = []

# Optional: use auto_arima to find the best (p,d,q) or manually set it
# from pmdarima.arima import auto_arima
# auto_model = auto_arima(series, seasonal=False, trace=True)
# order = auto_model.order

order = ARIMA_model.order  # You can tweak this or use auto_arima for optimal
for i in range(len(test)):
    model = ARIMA(history, order=order)
    model_fit = model.fit()
    output = model_fit.forecast()
    yhat = output[0]
    predictions.append(yhat)
    history.append(test[i])

# === Step 5: Evaluate
mae = mean_absolute_error(test, predictions)
rmse = mean_squared_error(test, predictions, squared=False)
print(f"\n ARIMA Evaluation:")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

#------------------------------------------------------------
# Step 1: Convert index to datetime
dfa = pd.concat([A_vola_Train, A_vola_Test]).reset_index()[['Date', 'Close']]
dfa = dfa.rename(columns={'Close': 'Open'})
dfa['Date'] = pd.to_datetime(dfa['Date'])

# Step 2: Filter using actual date
split_date = pd.to_datetime("2024-01-01")
train_df_full = dfa[dfa['Date'] < split_date]
test_df_full = dfa[dfa['Date'] >= split_date]

train = train_df_full['Open'].values
test = test_df_full['Open'].values
train_dates = train_df_full['Date'].values
test_dates = test_df_full['Date'].values

# === Get actual date indices
model_train = ARIMA(train, order=order)
model_train_fit = model_train.fit()
train_predictions = model_train_fit.predict()

train_rmse = mean_squared_error(train[1:], train_predictions[1:], squared=False)
test_rmse = mean_squared_error(test, predictions, squared=False)
print(f"Train RMSE: {train_rmse:.4f},  Test RMSE: {test_rmse:.4f}")

# === Step 5: Plot
plt.figure(figsize=(14, 6))

# Train set
plt.plot(train_dates[1:], train[1:], label='Train Actual', color='blue', alpha=0.6)
plt.plot(train_dates[1:], train_predictions[1:], label='Train Predicted', color='cyan', linestyle='--')

# Test set
plt.plot(test_dates, test, label='Test Actual', color='black')
plt.plot(test_dates, predictions, label='Test Predicted', color='orange', linestyle='--')

# Split line
plt.axvline(x=pd.to_datetime("2024-01-01"), color='gray', linestyle='--', label='Train/Test Split (2024)')

plt.title('ARIMA Predictions: Train vs Test')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#--------------------------------------------------------------------------
def get_drift_and_volatility(price_series):
    """
    Estimate daily (or weekly) drift and volatility from price series.
    
    Parameters:
    - price_series: pandas Series of stock prices (Close prices)
    
    Returns:
    - mu: mean log return (annualized)
    - sigma: std of log return (annualized)
    """
    log_returns = np.log(price_series / price_series.shift(1)).dropna()
    mu = log_returns.mean() * 52   # annualized drift (weekly data)
    sigma = log_returns.std() * np.sqrt(52)  # annualized volatility (weekly data)
    return mu, sigma

# Use your training dataset
price_series = A_vola_Train['Close']
mu, sigma = get_drift_and_volatility(price_series)

# Initial price
S0 = price_series.iloc[-1]

# Risk-free rate and maturity
r = 0.03     # 3% annual risk-free rate
T = 1        # 1 year to maturity
num_days = 52  # weekly steps
num_simulations = 10000
dt = T / num_days

def simulate_gbm(S0, mu, sigma, dt, num_days, num_simulations):
    """
    Simulates Geometric Brownian Motion (GBM) paths for stock prices.

    Parameters:
    - S0: Initial stock price
    - mu: Drift coefficient (expected return)
    - sigma: Volatility
    - dt: Time step (e.g., 1/252 for daily, 1/52 for weekly)
    - num_days: Number of time steps/ number of days in year here
    - num_simulations: Number of simulated paths

    Returns:
    - stock_price_paths: NumPy array of shape (num_days, num_simulations)
    """
    stock_price_paths = np.zeros((num_days, num_simulations))
    stock_price_paths[0] = S0

    for t in range(1, num_days):
        Z = np.random.randn(num_simulations)  # standard normal
        stock_price_paths[t] = stock_price_paths[t - 1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )

    return stock_price_paths

# From your reference code
stock_price_paths = simulate_gbm(S0, mu, sigma, dt, num_days, num_simulations)

def simulate_mc_call_put(S0, K, T, r, sigma, num_days, num_simulations, option_type='call'):
    """
    European option pricing via Monte Carlo simulation (Call or Put).
    """
    dt = T / num_days
    stock_price_paths = np.zeros((num_days, num_simulations))
    stock_price_paths[0] = S0

    for t in range(1, num_days):
        Z = np.random.randn(num_simulations)
        stock_price_paths[t] = stock_price_paths[t - 1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

    ST = stock_price_paths[-1]

    if option_type == 'call':
        payoffs = np.maximum(ST - K, 0)
    elif option_type == 'put':
        payoffs = np.maximum(K - ST, 0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    option_price = np.exp(-r * T) * np.mean(payoffs)
    return option_price, stock_price_paths

# Parameters
S0 = A_vola_Train['Close'].iloc[-1]
K = 220  # Strike price
T = 1    # 1 year to maturity
r = 0.03 # Assume 3% risk-free rate
sigma = A_vola_Train['Close'].pct_change().std() * np.sqrt(52)  # Weekly to annual volatility
num_days = 52
num_simulations = 10000

# Call Option
call_price, call_paths = simulate_mc_call_put(S0, K, T, r, sigma, num_days, num_simulations, 'call')
print("European Call Option Price (MC):", round(call_price, 4))

# Put Option
put_price, put_paths = simulate_mc_call_put(S0, K, T, r, sigma, num_days, num_simulations, 'put')
print("European Put Option Price (MC):", round(put_price, 4))

# Plot some simulated paths
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 6))
for i in range(10000):
    plt.plot(call_paths[:, i])

plt.title("Simulated Stock Price Paths (for Option Pricing)")
plt.xlabel("Time Steps (Weeks)")
plt.ylabel("Simulated Stock Price")
plt.axhline(K, color='black', linestyle='--', label='Strike Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

from scipy.stats import norm
import numpy as np

def black_scholes_call_put(S0, K, T, r, sigma, option_type='call'):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    return price

bs_call = black_scholes_call_put(S0, K, T, r, sigma, 'call')
bs_put = black_scholes_call_put(S0, K, T, r, sigma, 'put')

print("Black-Scholes Call Price:", round(bs_call, 4))
print("Black-Scholes Put Price:", round(bs_put, 4))

#--------------------------------------------------------------------
S_T = stock_price_paths[-1]  # final prices at maturity (shape: N,)
payoffs = np.maximum(S_T - K, 0) # Call option payoffs
payoffs = np.maximum(K - S_T, 0) # Put option payoffs 
option_price = np.exp(-r * T) * np.mean(payoffs)
print(f'option_price: {option_price:.4f}')
#------------------------------------------------------------------

