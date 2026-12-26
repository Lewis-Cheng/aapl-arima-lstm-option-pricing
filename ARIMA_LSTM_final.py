# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
from tensorflow.keras.layers import Input, Dense, LSTM, Add, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2
import warnings
from scipy.stats import norm

# Suppress FutureWarning messages for cleaner output
warnings.simplefilter(action='ignore', category=FutureWarning)

def process(file_name):
    df = pd.read_csv(file_name)
    df = df.reset_index()
    df = df.rename(columns={'Price': 'Date'})  
    df = df.iloc[2:] 
    df = df.drop(columns=['index'], errors='ignore')  
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df.loc[:, df.columns != 'Date'] = df.loc[:, df.columns != 'Date'].apply(pd.to_numeric, errors='coerce')
    return df

# Function to resample data to weekly frequency
def resample_to_weekly(df):
    """Resample daily stock data to weekly aggregates."""
    df = df.set_index('Date')
    weekly_df = df.resample('W-FRI').agg({
        'Year': 'first',
        'Close': 'mean',
        'High': 'max',
        'Low': 'min',
        'Open': 'first',
        'Volume': 'sum'
    })
    return weekly_df

# Data augmentation function for residuals
def augment_residuals(residuals, seq_length, noise_std=0.5, slide_step=4):
    """Augment residuals with noise injection and window slicing."""
    residuals = residuals.values
    X, y = [], []
    for i in range(0, len(residuals) - seq_length, slide_step):
        window = residuals[i:i + seq_length]
        target = residuals[i + seq_length]
        noise = np.random.normal(0, noise_std, size=window.shape)
        augmented_window = window + noise
        X.append(augmented_window)
        y.append(target)
    return np.array(X), np.array(y)

# Hybrid ARIMA-LSTM model using neural network approximation
def build_lstm_model(seq_length, lstm_units):
    model = Sequential()
    model.add(LSTM(lstm_units, activation='relu', input_shape=(seq_length, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def augment_residuals(residuals, seq_length, noise_std, slide_step):
    X, y = [], []
    for i in range(0, len(residuals) - seq_length, slide_step):
        seq = residuals[i:i + seq_length].values
        target = residuals.iloc[i + seq_length]
        X.append(seq + np.random.normal(0, noise_std, seq_length))
        y.append(target)
    return np.array(X), np.array(y)

def hybrid_recursive_forecast(train_series, test_series, seq_length=10, lstm_units=50, epochs=50, noise_std=0.05, slide_step=1):
    # Ensure train_series is numeric
    train_series = pd.to_numeric(train_series, errors='coerce').dropna()
    
    # Fit ARIMA model
    arima_model = ARIMA(train_series, order=(7,1,14))
    arima_fit = arima_model.fit()
    
    # Get ARIMA fitted values and residuals
    arima_fitted = arima_fit.fittedvalues
    residuals = train_series - arima_fitted
    
    # Augment residuals for training
    X, y = augment_residuals(residuals, seq_length, noise_std, slide_step)
    
    # Split into training and validation sets (80% train, 20% validation)
    split_index = int(0.8 * len(X))
    X_train, X_val = X[:split_index], X[split_index:]
    y_train, y_val = y[:split_index], y[split_index:]
    
    # Scale the data
    scaler = MinMaxScaler()
    X_train_reshaped = X_train.reshape(-1, 1)
    scaler.fit(X_train_reshaped)
    X_train_scaled = scaler.transform(X_train_reshaped).reshape(X_train.shape[0], seq_length, 1)
    X_val_scaled = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape[0], seq_length, 1)
    y_train_scaled = scaler.transform(y_train.reshape(-1, 1))
    y_val_scaled = scaler.transform(y_val.reshape(-1, 1))
    
    # Build and train the LSTM model
    lstm_model = build_lstm_model(seq_length, lstm_units)
    history = lstm_model.fit(
        X_train_scaled, y_train_scaled,
        epochs=epochs,
        batch_size=32,
        verbose=1,
        validation_data=(X_val_scaled, y_val_scaled)
    )
    
    # Predict residuals for training data
    train_residual_preds_scaled = lstm_model.predict(X_train_scaled)
    train_residual_preds = scaler.inverse_transform(train_residual_preds_scaled).flatten()
    
    # Indices for training predictions
    pred_indices = range(seq_length, seq_length + len(train_residual_preds))
    pred_indices = [i for i in pred_indices if i < len(arima_fitted)]
    
    # Compute training predictions
    train_preds = arima_fitted.iloc[pred_indices] + train_residual_preds[:len(pred_indices)]
    actual_train = train_series.iloc[pred_indices]
    
    # Calculate training metrics
    train_mse = mean_squared_error(actual_train, train_preds)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(actual_train, train_preds)
    print(f"Training MSE: {train_mse:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
    
    # **Calculate training errors**
    train_errors = (actual_train - train_preds).values
    
    # Testing forecasts
    history_data = list(train_series[-seq_length:])
    forecasts = []
    residuals_series = pd.Series(residuals)
    for t in range(len(test_series)):
        arima_forecast = arima_fit.forecast(steps=1)[0]
        residual_history = residuals_series[-seq_length:].values if len(residuals_series) >= seq_length else np.pad(residuals_series.values, (seq_length - len(residuals_series), 0), 'constant')
        input_seq = np.array(residual_history).reshape(1, seq_length, 1)
        input_seq_scaled = scaler.transform(input_seq.reshape(-1, 1)).reshape(1, seq_length, 1)
        residual_forecast_scaled = lstm_model.predict(input_seq_scaled, verbose=0)[0, 0]
        residual_forecast = scaler.inverse_transform([[residual_forecast_scaled]])[0, 0]
        forecast = arima_forecast + residual_forecast
        forecasts.append(forecast)
        actual = test_series.iloc[t]
        history_data.append(actual)
        arima_fit = arima_fit.append([actual], refit=False)
        new_residual = actual - arima_fit.forecast(steps=1)[0]
        residuals_series = pd.concat([residuals_series, pd.Series([new_residual])], ignore_index=True)
    
    # Calculate testing metrics
    test_mse = mean_squared_error(test_series, forecasts)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(test_series, forecasts)
    print(f"Testing MSE: {test_mse:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
    
    # **Calculate testing errors**
    test_errors = test_series.values - np.array(forecasts)
    
    # **Return forecasts, history, and errors**
    return forecasts, history, train_errors, test_errors

# Main block
if __name__ == "__main__":
    # Example placeholder data (replace with your actual data)
    dates = pd.date_range(start='2020-01-01', periods=200, freq='D')
    train_series = pd.Series(np.random.randn(150), index=dates[:150])
    test_series = pd.Series(np.random.randn(50), index=dates[150:])
    
    # Call the function with all returned values
    forecasts, history, train_errors, test_errors = hybrid_recursive_forecast(train_series, test_series)
    
    # Plot training and validation MSE per epoch
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training MSE')
    plt.plot(history.history['val_loss'], label='Validation MSE')
    plt.title('Training and Validation MSE per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MSE (Scaled)')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # **Plot error histograms**
    plt.figure(figsize=(12, 6))
    
    # Training error histogram
    plt.subplot(1, 2, 1)
    plt.hist(train_errors, bins=30, alpha=0.7, label='Training Errors')
    plt.title('Training Error Histogram')
    plt.xlabel('Error')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Testing error histogram
    plt.subplot(1, 2, 2)
    plt.hist(test_errors, bins=30, alpha=0.7, label='Testing Errors', color='orange')
    plt.title('Testing Error Histogram')
    plt.xlabel('Error')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.tight_layout()
    plt.show()



# Drift and volatility estimation
def get_drift_and_volatility(price_series):
    if not isinstance(price_series, pd.Series):
        raise TypeError(f"price_series must be a pandas Series, got {type(price_series)}")
    
    # Ensure numeric data
    price_series = pd.to_numeric(price_series, errors='coerce')
    
    # Drop NaN values from the original series
    price_series = price_series.dropna()
    
    # Compute price ratios, replacing inf with NaN
    ratios = price_series / price_series.shift(1)
    ratios = ratios.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Compute log returns
    log_returns = np.log(ratios)
    
    # Calculate annualized drift (mu) and volatility (sigma)
    mu = log_returns.mean() * 52  # Assuming weekly data
    sigma = log_returns.std() * np.sqrt(52)
    
    return mu, sigma, log_returns

# Function to simulate Geometric Brownian Motion
def Monte_carlo(S0, mu, sigma, T, dt, num_simulations):
    """Simulate stock price paths using GBM with standard Monte Carlo."""
    num_steps = int(T / dt)
    paths = np.zeros((num_steps, num_simulations))
    paths[0] = S0
    for t in range(1, num_steps):
        Z = np.random.standard_normal(num_simulations)
        paths[t] = paths[t - 1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )
    return paths

# Black-Scholes option pricing
def black_scholes_call_put(S0, K, T, r, sigma, option_type='call'):
    """
    Calculate the Black-Scholes price for a European call or put option.
    
    Parameters:
    - S0: Current stock price
    - K: Strike price
    - T: Time to maturity (years)
    - r: Risk-free rate (annualized)
    - sigma: Volatility (annualized)
    - option_type: 'call' or 'put'
    
    Returns:
    - price: Option price
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    return price

# Main execution block
if __name__ == "__main__":
    # Load and preprocess data
    train_data = process('apple_train.csv')
    test_data = process('apple_test.csv')
    train_series = resample_to_weekly(train_data)['Close']
    test_series = resample_to_weekly(test_data)['Close']
    
    # Perform recursive forecasting with the hybrid model
    forecasts, history = hybrid_recursive_forecast(
        train_series, test_series, 
        seq_length=4, 
        lstm_units=50, 
        epochs=20, 
        noise_std=0.1, 
        slide_step=1
    )
    
        # Plot Training and Validation MSE per epoch
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training MSE')
    plt.plot(history.history['val_loss'], label='Validation MSE')
    plt.title('Training and Validation MSE per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.show()
    
    
    # Plot the forecasting results
    plt.figure(figsize=(14, 7))
    plt.plot(train_series.index, train_series, label='Training Data')
    plt.plot(test_series.index, test_series, label='Test Data')
    plt.plot(test_series.index, forecasts, label='Recursive Hybrid Forecast', linestyle='--')
    plt.title('Recursive ARIMA-LSTM Forecast with Neural Network Approximation')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
    
    # Evaluate the forecast
    rmse = np.sqrt(mean_squared_error(test_series, forecasts))
    mae = mean_absolute_error(test_series, forecasts)
    print(f"Forecast RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    # Estimate drift and volatility
    mu, sigma, log_returns = get_drift_and_volatility(train_series)
    drift_series = log_returns.cumsum() * 52
    plt.figure(figsize=(14, 7))
    plt.plot(train_series.index[1:], drift_series, label=f'Estimated Drift (Annualized μ = {mu:.4f})')
    plt.title('Estimated Drift Over Time')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Log Return (Annualized)')
    plt.legend()
    plt.show()
    print(f"Estimated Drift (μ): {mu:.4f}, Volatility (σ): {sigma:.4f}")
    
    # Price European call and put options using Monte Carlo
    S0 = train_series.iloc[-1]  # Current stock price
    K = 220  # Strike price
    T = 1    # Time to maturity (1 year)
    r = 0.03 # Risk-free rate
    num_simulations = 10000
    dt = T / 52
    
    paths = Monte_carlo(S0, r, sigma, T, dt, num_simulations)
    ST = paths[-1]
    call_payoffs = np.maximum(ST - K, 0)
    put_payoffs = np.maximum(K - ST, 0)
    call_price = np.exp(-r * T) * np.mean(call_payoffs)
    put_price = np.exp(-r * T) * np.mean(put_payoffs)
    
    # Plot the GBM simulations
    time_steps = np.linspace(0, T, int(T * 52))
    plt.figure(figsize=(14, 7))
    for i in range(min(10, paths.shape[1])):
        plt.plot(time_steps, paths[:, i], lw=0.5, alpha=0.5)
    plt.axhline(K, color='k', linestyle='--', label=f'Strike Price = {K}')
    plt.title('MC Simulations for Option Pricing')
    plt.xlabel('Time (Years)')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
    
    # Calculate Black-Scholes prices
    bs_call = black_scholes_call_put(S0, K, T, r, sigma, 'call')
    bs_put = black_scholes_call_put(S0, K, T, r, sigma, 'put')
    
    # Print results
    print(f"Monte Carlo European Call Option Price: {call_price:.4f}")
    print(f"Monte Carlo European Put Option Price: {put_price:.4f}")
    print(f"Black-Scholes Call Price: {bs_call:.4f}")
    print(f"Black-Scholes Put Price: {bs_put:.4f}")
    print(f"Difference between MC and BS Call: {abs(call_price - bs_call):.4f}")
    print(f"Difference between MC and BS Put: {abs(put_price - bs_put):.4f}")