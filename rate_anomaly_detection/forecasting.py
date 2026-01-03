import matplotlib.pyplot as plt
import pandas as pd
from keras import Sequential
from keras.src.layers import LSTM, Dense
from prophet import Prophet
import statsmodels.api as sm
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from rate_anomaly_detection.constant import date_field, date_label, rate_label, rate_field, actual, color_black


def forecast_arima(df, steps):
    model = ARIMA(df[rate_field], order=(5, 1, 0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return forecast.values


def fit_prophet(df, steps):
    df_prophet = df[[date_field, rate_field]].rename(columns={date_field: 'ds', rate_field: 'y'})
    model = Prophet()
    model.fit(df_prophet)
    future = model.make_future_dataframe(periods=steps)
    forecast = model.predict(future)
    forecast_tail = forecast.tail(steps)
    return forecast_tail['yhat'].values

# Forecast using Holt-Winters Exponential Smoothing
def forecast_holt_winters(df, steps):
    model = ExponentialSmoothing(df[rate_field], trend='add', seasonal=None)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps)
    return df, forecast

# Forecast using XGBoost


def forecast_xgboost(df, steps):
    df = df.copy()
    df['t'] = np.arange(len(df))
    X, y = df[['t']], df[rate_field]
    model = xgb.XGBRegressor()
    model.fit(X, y)

    future_t = np.arange(len(df), len(df) + steps).reshape(-1, 1)
    forecast = model.predict(future_t)
    return forecast.flatten()

def forecast_lstm(df, steps, look_back=5, epochs=20):
    # Scale data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[[rate_field]])

    # Prepare sequences
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i - look_back:i])
        y.append(scaled_data[i])
    X, y = np.array(X), np.array(y)

    # Reshape to LSTM input: [samples, timesteps, features]
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Build model
    model = Sequential([
        LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=epochs, verbose=0)

    # Forecast
    last_seq = scaled_data[-look_back:].reshape(1, look_back, 1)
    forecast_scaled = []
    for _ in range(steps):
        pred = model.predict(last_seq)[0, 0]
        forecast_scaled.append(pred)
        last_seq = np.append(last_seq[:, 1:, :], [[[pred]]], axis=1)

    forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1)).flatten()
    return df, forecast

def plot_forecast(df, forecasts, labels, steps=10):
    plt.figure(figsize=(12, 6))
    plt.plot(df[date_field], df[rate_field], label=actual, color=color_black)

    last_date = pd.to_datetime(df[date_field].iloc[-1])
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq='D')

    for forecast, label in zip(forecasts, labels):
        if len(forecast) != len(future_dates):
            print(f"Skipping {label} due to shape mismatch: forecast={len(forecast)}, dates={len(future_dates)}")
            continue
        plt.plot(future_dates, forecast, label=label)

    plt.title('Forecasting Comparison')
    plt.xlabel(date_label)
    plt.ylabel(rate_label)
    plt.legend()
    plt.tight_layout()
    plt.show()