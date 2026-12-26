import pandas as pd
import numpy as np
import yfinance as yf

apple_train = yf.download("AAPL" , start="1995-01-01" , end = "2016-12-31")
apple_train = apple_train.to_csv("apple_train")

apple_test = yf.download("AAPL" , start="2016-01-01" , end = "2016-12-31")
apple_test = apple_test.to_csv("apple_test")

def process(file_name):
    df = pd.read_csv(file_name)
    df = df.reset_index()
    df = df.rename(columns={'Price': 'Date'})
    df = df.iloc[2:]
    df = df.drop(columns=['index'])
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df.loc[:, df.columns != 'Date'] = df.loc[:, df.columns != 'Date'].apply(pd.to_numeric, errors='coerce')
    return df

apple_train = process('apple_train')
apple_test = process('apple_test')

def resample_to_weekly(df):
    df = df.set_index('Date')
    weekly_df = df.resample('W').agg({
        'Year': 'first',
        'Close': 'mean',          # Mean closing price of the week
        'High': 'max',            # Highest price of the week
        'Low': 'min',             # Lowest price of the week
        'Open': 'first',          # First opening price of the week
        'Volume': 'sum',          # Total volume of the week
    })
    return weekly_df

apple_train_w = resample_to_weekly(apple_train)
apple_test_w = resample_to_weekly(apple_test)


def volatility_cal(df):
    # Convert columns to numeric (handles strings/objects)
    df = df.copy()
    numeric_cols = ['Close', 'High', 'Low', 'Open']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Calculate Weekly Return
    df['Return'] = (df['Close'] - df['Open']) / df['Open']

    # Calculate Parkinson Volatility (with safeguards)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_hl = np.log(df['High'] / df['Low'])
    parkinson_vol = np.sqrt((1 / (4 * np.log(2))) * (log_hl ** 2))
    parkinson_vol = np.nan_to_num(parkinson_vol, nan=0.0, posinf=0.0, neginf=0.0)

    df['Daily_Volatility'] = parkinson_vol / np.sqrt(5)

    df['Annual_Volatility'] = df['Daily_Volatility'] * np.sqrt(252)

    df['Parkinson_Volatility'] = parkinson_vol

    return df

def calculate_volatility(df):
    df['Volatility'] = df['Return'].rolling(window=7).std() * np.sqrt(7)
    return df

A_vola_Train = volatility_cal(apple_train_w)
A_vola_Test = volatility_cal(apple_test_w)
A_vola_Train.to_csv('A_vola_Train')
A_vola_Test.to_csv('A_vola_Test')


