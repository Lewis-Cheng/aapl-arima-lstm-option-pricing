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
def build_hybrid_model(seq_length, lstm_units=50, hidden_units=8, dropout_rate=0, l2_reg=0.01):
    input_layer = Input(shape=(seq_length, 1))
    
    arima_approx = Dense(1, activation='linear')(input_layer[:, -1, :])  
    
    lstm_out = LSTM(lstm_units, activation='relu')(input_layer)
    
    hybrid_out = Add()([arima_approx, lstm_out])

    # MLP 
    mlp = Dense(hidden_units, activation='relu', kernel_regularizer=l2(l2_reg))(hybrid_out)
    mlp = Dropout(dropout_rate)(mlp)
    mlp = Dense(hidden_units, activation='relu', kernel_regularizer=l2(l2_reg))(mlp)
    mlp = Dropout(dropout_rate)(mlp)
    mlp_out = Dense(1)(mlp)
    

    
    model = Model(inputs=input_layer, outputs=mlp_out)
    model.compile(optimizer='adam', loss='mse')
    return model

# Recursive forecasting function using the hybrid model
def hybrid_recursive_forecast(train_series, test_series, seq_length, lstm_units, epochs, noise_std, slide_step):
    train_values = train_series.values
    
    split_index = int(len(train_series) * 0.8)
    
    X_train, y_train = [], []
    for i in range(seq_length, split_index):
        X_train.append(train_values[i - seq_length:i])
        y_train.append(train_values[i])
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    X_val, y_val = [], []
    for i in range(split_index, len(train_values)):
        X_val.append(train_values[i - seq_length:i])
        y_val.append(train_values[i])
    X_val = np.array(X_val)
    y_val = np.array(y_val)
    
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, 1)).reshape(X_train.shape[0], seq_length, 1)
    y_train_scaled = scaler.transform(y_train.reshape(-1, 1))
    X_val_scaled = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape[0], seq_length, 1)
    y_val_scaled = scaler.transform(y_val.reshape(-1, 1))
    
    # Build and train the hybrid model
    model = build_hybrid_model(seq_length, lstm_units)
    history = model.fit(X_train_scaled, y_train_scaled, epochs=epochs, batch_size=32, verbose=1, 
                        validation_data=(X_val_scaled, y_val_scaled))
    
    # Recursive forecasting 
    history_data = list(train_series[-seq_length:]) 
    forecasts = []
    for t in range(len(test_series)):
        input_seq = np.array(history_data[-seq_length:]).reshape(1, seq_length, 1)
        input_seq_scaled = scaler.transform(input_seq.reshape(-1, 1)).reshape(1, seq_length, 1)
        forecast_scaled = model.predict(input_seq_scaled, verbose=0)[0, 0]
        forecast = scaler.inverse_transform([[forecast_scaled]])[0, 0]
        forecasts.append(forecast)
        history_data.append(test_series.iloc[t])
    
    return forecasts, history

# Drift and volatility estimation
def get_drift_and_volatility(price_series):
    if not isinstance(price_series, pd.Series):
        raise TypeError(f"price_series must be a pandas Series, got {type(price_series)}")
    
    price_series = pd.to_numeric(price_series, errors='coerce')
    price_series = price_series.dropna()
    
    ratios = price_series / price_series.shift(1)
    ratios = ratios.replace([np.inf, -np.inf], np.nan).dropna()
    
    log_returns = np.log(ratios)
    
    mu = log_returns.mean() * 52  
    sigma = log_returns.std() * np.sqrt(52)
    
    return mu, sigma, log_returns

# Function to simulate Geometric Brownian Motion
def Monte_carlo(S0, mu, sigma, T, dt, num_simulations):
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
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    return price

# Main 
if __name__ == "__main__":
    train_data = process('apple_train.csv')
    test_data = process('apple_test.csv')
    train_series = resample_to_weekly(train_data)['Close']
    test_series = resample_to_weekly(test_data)['Close']
    
    forecasts, history = hybrid_recursive_forecast(
        train_series, test_series, 
        seq_length=4, 
        lstm_units=50, 
        epochs=20, 
        noise_std=0.1, 
        slide_step=1
    )
    
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training MSE')
    plt.plot(history.history['val_loss'], label='Validation MSE')
    plt.title('Training and Validation MSE per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.show()
    
    
    plt.figure(figsize=(14, 7))
    plt.plot(train_series.index, train_series, label='Training Data')
    plt.plot(test_series.index, test_series, label='Test Data')
    plt.plot(test_series.index, forecasts, label='Recursive Hybrid Forecast', linestyle='--')
    plt.title('Recursive ARIMA-LSTM Forecast with Neural Network Approximation')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
    
    rmse = np.sqrt(mean_squared_error(test_series, forecasts))
    mae = mean_absolute_error(test_series, forecasts)
    print(f"Forecast RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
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
    S0 = train_series.iloc[-1]  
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
    for i in range(min(1000, paths.shape[1])):
        plt.plot(time_steps, paths[:, i], lw=0.5, alpha=0.5)
    plt.axhline(K, color='k', linestyle='--', label=f'Strike Price = {K}')
    plt.title('MC Simulations for Option Pricing')
    plt.xlabel('Time (Years)')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
    
    bs_call = black_scholes_call_put(S0, K, T, r, sigma, 'call')
    bs_put = black_scholes_call_put(S0, K, T, r, sigma, 'put')
    
    print(f"Monte Carlo European Call Option Price: {call_price:.4f}")
    print(f"Monte Carlo European Put Option Price: {put_price:.4f}")
    print(f"Black-Scholes Call Price: {bs_call:.4f}")
    print(f"Black-Scholes Put Price: {bs_put:.4f}")
    print(f"Difference between MC and BS Call: {abs(call_price - bs_call):.4f}")
    print(f"Difference between MC and BS Put: {abs(put_price - bs_put):.4f}")