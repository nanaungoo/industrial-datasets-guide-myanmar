# 🔧 အခန်း (၄) - Data Preprocessing နှင့် Feature Engineering

## Data Preprocessing ဆိုတာ ဘာလဲ

**Data Preprocessing** သည် raw data ကို machine learning model အတွက် သင့်လျော်အောင် ပြင်ဆင်ခြင်းဖြစ်သည်။

---

## 1. Missing Value Handling

### Strategies

| Strategy | အသုံးပြုပုံ | ဥပမာ |
|----------|------------|------|
| **Drop** | Missing များလွန်းလျှင် | `df.dropna()` |
| **Forward Fill** | Time-series | `df.fillna(method='ffill')` |
| **Backward Fill** | Time-series | `df.fillna(method='bfill')` |
| **Mean/Median** | Numerical | `df.fillna(df.mean())` |
| **Interpolation** | Time-series | `df.interpolate()` |

```python
# Time-series အတွက် interpolation
df['temperature'] = df['temperature'].interpolate(method='time')

# Categorical အတွက် mode
df['status'] = df['status'].fillna(df['status'].mode()[0])
```

---

## 2. Data Scaling

### Normalization vs Standardization

| Method | Formula | Use Case |
|--------|---------|----------|
| **Min-Max** | (x - min) / (max - min) | Bounded data |
| **Standard** | (x - mean) / std | Normal distribution |
| **Robust** | (x - median) / IQR | Outliers ရှိလျှင် |

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

# Min-Max Normalization
scaler = MinMaxScaler()
df[['temp_scaled', 'vib_scaled']] = scaler.fit_transform(
    df[['temperature', 'vibration']]
)

# Standardization
scaler = StandardScaler()
df_standardized = pd.DataFrame(
    scaler.fit_transform(df[features]),
    columns=features
)
```

---

## 3. Outlier Handling

```python
def handle_outliers_iqr(df, column, method='clip'):
    """Outlier ကို handle ခြင်း"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    if method == 'clip':
        df[column] = df[column].clip(lower, upper)
    elif method == 'remove':
        df = df[(df[column] >= lower) & (df[column] <= upper)]
    return df
```

---

## Feature Engineering

### Time-Series Features

```python
def extract_time_features(df, timestamp_col='timestamp'):
    """Time-based features ထုတ်ခြင်း"""
    df['hour'] = df[timestamp_col].dt.hour
    df['day_of_week'] = df[timestamp_col].dt.dayofweek
    df['month'] = df[timestamp_col].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    return df
```

### Statistical Features

```python
def extract_statistical_features(series, window=100):
    """Statistical features ထုတ်ခြင်း"""
    return {
        'mean': series.rolling(window).mean(),
        'std': series.rolling(window).std(),
        'min': series.rolling(window).min(),
        'max': series.rolling(window).max(),
        'rms': np.sqrt((series**2).rolling(window).mean()),
        'kurtosis': series.rolling(window).kurt(),
        'skewness': series.rolling(window).skew()
    }
```

### Frequency Domain Features

```python
from scipy.fft import fft

def extract_fft_features(signal, sampling_rate=1000):
    """FFT-based features ထုတ်ခြင်း"""
    fft_vals = np.abs(fft(signal))
    freqs = np.fft.fftfreq(len(signal), 1/sampling_rate)

    # Positive frequencies only
    pos_mask = freqs > 0
    fft_vals = fft_vals[pos_mask]
    freqs = freqs[pos_mask]

    return {
        'fft_mean': np.mean(fft_vals),
        'fft_std': np.std(fft_vals),
        'fft_max': np.max(fft_vals),
        'dominant_freq': freqs[np.argmax(fft_vals)],
        'spectral_energy': np.sum(fft_vals**2)
    }
```

### Rolling Window Features

```python
def create_rolling_features(df, column, windows=[10, 50, 100]):
    """Rolling window features ဖန်တီးခြင်း"""
    for w in windows:
        df[f'{column}_rolling_mean_{w}'] = df[column].rolling(w).mean()
        df[f'{column}_rolling_std_{w}'] = df[column].rolling(w).std()
        df[f'{column}_rolling_min_{w}'] = df[column].rolling(w).min()
        df[f'{column}_rolling_max_{w}'] = df[column].rolling(w).max()
    return df
```

### Lag Features

```python
def create_lag_features(df, column, lags=[1, 2, 3, 5, 10]):
    """Lag features ဖန်တီးခြင်း"""
    for lag in lags:
        df[f'{column}_lag_{lag}'] = df[column].shift(lag)
    return df
```

---

## Complete Preprocessing Pipeline

```python
class IndustrialDataPreprocessor:
    def __init__(self):
        self.scalers = {}

    def fit_transform(self, df, numeric_cols, categorical_cols):
        # 1. Handle missing values
        df = self._handle_missing(df, numeric_cols, categorical_cols)

        # 2. Extract time features
        if 'timestamp' in df.columns:
            df = extract_time_features(df)

        # 3. Create rolling features
        for col in numeric_cols:
            df = create_rolling_features(df, col)

        # 4. Scale numeric features
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        self.scalers['numeric'] = scaler

        # 5. Encode categorical
        for col in categorical_cols:
            df[col] = pd.Categorical(df[col]).codes

        return df

    def _handle_missing(self, df, numeric_cols, categorical_cols):
        for col in numeric_cols:
            df[col] = df[col].interpolate()
        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
        return df
```

---

## လေ့ကျင့်ခန်း

1. Sensor data တွင် missing values ကို interpolation ဖြင့် fill ပါ
2. Statistical features (mean, std, rms, kurtosis) ထုတ်ပါ
3. Rolling window features ဖန်တီးပြီး visualization လုပ်ပါ

---

**နောက်အခန်း:** [Basic ML Models မိတ်ဆက်](./05-basic-ml.md)
