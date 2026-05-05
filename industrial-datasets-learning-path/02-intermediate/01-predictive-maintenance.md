# 🔮 အခန်း (၁) - Predictive Maintenance

## Predictive Maintenance ဆိုတာ ဘာလဲ

**Predictive Maintenance (PdM)** သည် sensor data ကို အသုံးပြု၍ စက်ပစ္စည်း ချို့ယွင်းမှုကို ကြိုတင်ခန့်မှန်းခြင်းဖြစ်သည်။

---

## Maintenance Strategies

```
┌─────────────────────────────────────────────────┐
│           Maintenance Evolution                  │
├─────────────────────────────────────────────────┤
│                                                  │
│  Reactive ──▶ Preventive ──▶ Predictive         │
│  (ပျက်မှပြင်)   (ပုံမှန်ပြင်)    (ကြိုတင်ခန့်မှန်း)      │
│                                                  │
│  ဈေးအကြီးဆုံး  ──────────────▶  ဈေးအသက်သာဆုံး  │
│                                                  │
└─────────────────────────────────────────────────┘
```

| Strategy | ရှင်းလင်းချက် | Cost |
|----------|--------------|------|
| **Reactive** | ပျက်မှ ပြင်ခြင်း | အမြင့်ဆုံး |
| **Preventive** | ပုံမှန် စစ်ဆေးခြင်း | အလယ်အလတ် |
| **Predictive** | ဒေတာဖြင့် ကြိုတင်ခန့်မှန်းခြင်း | အနည်းဆုံး |

---

## Key Concepts

### Remaining Useful Life (RUL)

စက်ပစ္စည်း ဆက်လက်အသုံးပြုနိုင်သော ကျန်ရှိသည့် အချိန်

```
Current Time ──────────────────── Failure
     │                               │
     │◄─────── RUL ────────────────▶│
     │                               │
  Now                            Predicted
```

### Run-to-Failure Data

စက်ပစ္စည်း စတင်အသုံးပြုချိန်မှ ပျက်စီးသည်အထိ ဒေတာ ကောက်ယူခြင်း

**သက်ဆိုင်သော Datasets:**
- **C-MAPSS / CMAPSS Jet Engine** - Aircraft engine run-to-failure
- **NASA Bearing** - Bearing vibration to failure
- **FEMTO (PRONOSTIA)** - Bearing prognostics
- **Li-ion Battery Aging** - Battery degradation
- **Milling / Milling Wear** - Tool wear

---

## Predictive Maintenance Pipeline

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ Sensors  │──▶│ Feature  │──▶│   ML     │──▶│   RUL    │
│  Data    │   │Engineering│   │  Model   │   │Prediction│
└──────────┘   └──────────┘   └──────────┘   └──────────┘
    │               │              │              │
 Vibration      Statistical    LSTM/XGBoost   Alert System
 Temperature    Frequency      Random Forest  Maintenance
 Pressure       Time-domain    Gradient Boost  Schedule
```

---

## Datasets for Predictive Maintenance

### 1. C-MAPSS / CMAPSS Jet Engine

Turbofan engine run-to-failure simulation data

| Subset | Train Engines | Test Engines | Conditions |
|--------|--------------|--------------|------------|
| FD001 | 100 | 100 | 1 condition |
| FD002 | 260 | 259 | 6 conditions |
| FD003 | 100 | 100 | 1 condition, 2 faults |
| FD004 | 248 | 249 | 6 conditions, 2 faults |

**Data Format:**
```
Engine_ID  Cycle  Op_Setting_1  Op_Setting_2  ...  Sensor_21
1          1      -0.0007       -0.0004       ...  2388.02
1          2      0.0019        -0.0003       ...  2388.01
...
```

### 2. NASA Bearing Dataset

Bearing vibration data from run-to-failure experiments

**Data Format:**
```
Timestamp    Bearing_1_X    Bearing_1_Y    Bearing_2_X    Bearing_2_Y
2003-10-22   0.053          -0.075         0.054          -0.069
```

### 3. FEMTO (PRONOSTIA)

IEEE Prognostics Challenge bearing dataset

### 4. AI4I 2020 Predictive Maintenance

Synthetic predictive maintenance dataset

**Features:**
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

**Target:** Machine failure (binary)

---

## RUL Prediction Model

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def prepare_rul_data(df, max_cycles):
    """RUL label ဖန်တီးခြင်း"""
    df['RUL'] = df.groupby('Engine_ID')['Cycle'].transform(
        lambda x: max_cycles[x.name] - x
    )
    return df

def train_rul_model(X_train, y_train, X_test, y_test):
    """RUL prediction model train ခြင်း"""
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")

    return model, y_pred
```

### LSTM for RUL Prediction

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def build_lstm_model(input_shape):
    """LSTM model တည်ဆောက်ခြင်း"""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    return model

# Usage
model = build_lstm_model((sequence_length, n_features))
history = model.fit(
    X_train_seq, y_train,
    validation_data=(X_test_seq, y_test),
    epochs=50,
    batch_size=32
)
```

---

## Evaluation Metrics for RUL

| Metric | Formula | Use Case |
|--------|---------|----------|
| **RMSE** | √(mean((y-ŷ)²)) | Overall accuracy |
| **MAE** | mean(|y-ŷ|) | Average error |
| **Score (PHM)** | Asymmetric penalty | Early vs late prediction |

```python
def phm_score(y_true, y_pred):
    """PHM Society scoring function"""
    d = y_pred - y_true
    score = np.where(d < 0,
        np.exp(-d/13) - 1,  # Late prediction (penalize more)
        np.exp(d/10) - 1    # Early prediction
    )
    return np.sum(score)
```

---

## လေ့ကျင့်ခန်း

1. CMAPSS Jet Engine data ကို load ပြီး RUL label ဖန်တီးပါ
2. Feature engineering လုပ်ပြီး Gradient Boosting model train လုပ်ပါ
3. LSTM model ဖြင့် RUL prediction လုပ်ပြီး RMSE, MAE တွက်ပါ

---

**နောက်အခန်း:** [Fault Detection နှင့် Diagnosis](./02-fault-detection.md)
