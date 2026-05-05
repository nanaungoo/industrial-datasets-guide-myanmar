# 📈 အခန်း (၄) - Time-Series Forecasting

## Time-Series Forecasting ဆိုတာ ဘာလဲ

**Time-Series Forecasting** သည် ယခင်ဒေတာများကို အခြေခံ၍ အနာဂတ်တန်ဖိုးများကို ခန့်မှန်းခြင်းဖြစ်သည်။

---

## Industrial Time-Series Datasets

| Dataset | Domain | Frequency | Length |
|---------|--------|-----------|--------|
| **Electricity Load Diagrams** | Energy | 15-min | 3 years |
| **Beijing PM2.5** | Environment | Hourly | 5 years |
| **Air Quality** | Environment | Hourly | 1 year |
| **Brent Oil Prices** | Energy | Daily | 30+ years |
| **Power Consumption Tetouan** | Energy | 15-min | 1 year |
| **ECO Dataset** | Energy | 1-sec | 8 months |
| **GREEND** | Energy | 1-sec | 1 year |
| **Oil and Gas** | Energy | Monthly | 20+ years |

---

## Time-Series Analysis Techniques

### 1. Decomposition

```python
from statsmodels.tsa.seasonal import seasonal_decompose

def decompose_time_series(df, column, period=24):
    """Time-series decomposition"""
    result = seasonal_decompose(df[column], model='additive', period=period)

    fig, axes = plt.subplots(4, 1, figsize=(12, 8))
    result.observed.plot(ax=axes[0], title='Observed')
    result.trend.plot(ax=axes[1], title='Trend')
    result.seasonal.plot(ax=axes[2], title='Seasonal')
    result.resid.plot(ax=axes[3], title='Residual')
    plt.tight_layout()
    plt.show()
```

### 2. Stationarity Testing

```python
from statsmodels.tsa.stattools import adfuller

def test_stationarity(series):
    """Augmented Dickey-Fuller test"""
    result = adfuller(series)
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    print(f'Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value:.4f}')

    if result[1] < 0.05:
        print("Series is stationary")
    else:
        print("Series is non-stationary")
```

### 3. Autocorrelation Analysis

```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def plot_acf_pacf(series, lags=50):
    """ACF နှင့် PACF plot"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series, lags=lags, ax=axes[0])
    plot_pacf(series, lags=lags, ax=axes[1])
    plt.tight_layout()
    plt.show()
```

---

## Forecasting Models

### 1. ARIMA / SARIMA

```python
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

def train_arima(train_data, order=(1, 1, 1)):
    """ARIMA model train ခြင်း"""
    model = ARIMA(train_data, order=order)
    fitted = model.fit()
    return fitted

def train_sarima(train_data, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24)):
    """SARIMA model train ခြင်း"""
    model = SARIMAX(train_data, order=order, seasonal_order=seasonal_order)
    fitted = model.fit()
    return fitted
```

### 2. Prophet (Facebook)

```python
from prophet import Prophet

def train_prophet(df, date_col, value_col):
    """Prophet model train ခြင်း"""
    prophet_df = df[[date_col, value_col]].rename(
        columns={date_col: 'ds', value_col: 'y'}
    )

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=24, freq='H')
    forecast = model.predict(future)

    return model, forecast
```

### 3. LSTM for Time-Series

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def create_sequences(data, seq_length):
    """Sequence data ဖန်တီးခြင်း"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def build_lstm_forecaster(seq_length, n_features):
    """LSTM forecasting model"""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(seq_length, n_features)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

### 4. XGBoost for Time-Series

```python
import xgboost as xgb

def create_time_features(df, target_col):
    """Time-based features ဖန်တီးခြင်း"""
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['day_of_year'] = df.index.dayofyear

    # Lag features
    for lag in [1, 2, 3, 6, 12, 24]:
        df[f'lag_{lag}'] = df[target_col].shift(lag)

    # Rolling features
    for window in [3, 6, 12, 24]:
        df[f'rolling_mean_{window}'] = df[target_col].rolling(window).mean()
        df[f'rolling_std_{window}'] = df[target_col].rolling(window).std()

    return df.dropna()

def train_xgboost(X_train, y_train, X_test, y_test):
    """XGBoost model train ခြင်း"""
    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective='reg:squarederror'
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              early_stopping_rounds=20,
              verbose=False)
    return model
```

---

## Practical Example: Electricity Load Forecasting

```python
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load Electricity Load Diagrams
df = pd.read_csv('electricity_load.csv', parse_dates=['timestamp'])
df = df.set_index('timestamp')

# Feature engineering
df = create_time_features(df, 'load')

# Train/test split
train_size = int(len(df) * 0.8)
train = df[:train_size]
test = df[train_size:]

feature_cols = ['hour', 'day_of_week', 'month'] + \
               [f'lag_{i}' for i in [1, 2, 3, 6, 12, 24]] + \
               [f'rolling_mean_{i}' for i in [3, 6, 12, 24]]

X_train = train[feature_cols]
y_train = train['load']
X_test = test[feature_cols]
y_test = test['load']

# XGBoost model
model = train_xgboost(X_train, y_train, X_test, y_test)
y_pred = model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# Plot
plt.figure(figsize=(12, 6))
plt.plot(y_test.values[-100:], label='Actual')
plt.plot(y_pred[-100:], label='Predicted')
plt.legend()
plt.title('Electricity Load Forecasting')
plt.show()
```

---

## လေ့ကျင့်ခန်း

1. Electricity Load Diagrams dataset ကို load ပြီး decomposition လုပ်ပါ
2. ARIMA model ဖြင့် forecast လုပ်ပြီး RMSE တွက်ပါ
3. LSTM model ဖြင့် forecast လုပ်ပြီး ARIMA နှင့် နှိုင်းယှဉ်ပါ

---

**နောက်အခန်း:** [Condition Monitoring](./05-condition-monitoring.md)
